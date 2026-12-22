"""Compare models, select one, calibrate its interval, evaluate once on the test set, save."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import platform
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, train_test_split

from . import evaluate, monitoring
from .config import (
    COVERAGE_TOLERANCE,
    MIN_GAIN_VS_DUMMY,
    RAW_CSV,
    REPORTS_DIR,
    TARGET,
    UNIT,
    Settings,
    model_dir,
)
from .data import Dataset, SchemaError, load_training_data, row_hashes
from .features import DepreciationRule, candidates, with_name_encoding
from .predict import (
    EXPLAINED,
    METADATA_FILE,
    MODEL_COLUMNS,
    MODEL_FILE,
    ModelUnavailableError,
    Predictor,
    interval,
    point_predict,
)

logger = logging.getLogger("car_price.train")

BASELINES = ("dummy_median", "depreciation_rule")


def random_folds(frame: pd.DataFrame, cfg: Settings) -> Iterator:
    for repeat in range(cfg.cv_repeats):
        yield from KFold(cfg.cv_splits, shuffle=True, random_state=cfg.seed + repeat).split(frame)


def grouped_folds(frame: pd.DataFrame, cfg: Settings) -> Iterator:
    """All rows of one vehicle model stay on the same side: simulates an unknown model."""
    for repeat in range(cfg.cv_repeats):
        folds = GroupKFold(cfg.cv_splits, shuffle=True, random_state=cfg.seed + repeat)
        yield from folds.split(frame, groups=frame["Car_Name"])


def _score_fold(model, frame: pd.DataFrame, fit_idx, val_idx) -> dict:
    fit, val = frame.iloc[fit_idx], frame.iloc[val_idx]
    fitted = clone(model).fit(fit[MODEL_COLUMNS], fit[TARGET].to_numpy())
    pred = point_predict(fitted, val)
    scores = evaluate.regression_metrics(val[TARGET], pred)
    for segment in val["Vehicle_Type"].unique():
        mask = (val["Vehicle_Type"] == segment).to_numpy()
        part = evaluate.regression_metrics(val[TARGET][mask], pred[mask])
        scores[f"mae_{segment}"] = part["mae"]
        scores[f"median_ape_{segment}"] = part["median_ape"]
    return scores


def cross_validate(models: dict, frame: pd.DataFrame, folds: list, n_jobs: int) -> dict:
    """Mean and standard deviation of each metric over the validation folds."""
    jobs = [(name, fold) for name in models for fold in folds]
    scores = Parallel(n_jobs=n_jobs)(
        delayed(_score_fold)(models[name], frame, *fold) for name, fold in jobs
    )
    table = pd.DataFrame(scores)
    table["model"] = [name for name, _ in jobs]
    out = {}
    for name in models:
        part = table[table["model"] == name].drop(columns="model")
        out[name] = {f"{c}_mean": float(part[c].mean()) for c in part}
        out[name] |= {f"{c}_std": float(part[c].std()) for c in part}
        out[name]["mae_folds"] = [float(v) for v in part["mae"]]
    return out


def fold_wins(cv: dict, selected: str) -> dict[str, float]:
    """Share of folds where each model has a lower MAE than the selected one."""
    reference = np.array(cv[selected]["mae_folds"])
    return {
        n: float((np.array(v["mae_folds"]) < reference).mean())
        for n, v in cv.items()
        if n != selected
    }


def model_parameters(model) -> dict[str, float]:
    """Readable parameter of the business rule, empty for other models."""
    if isinstance(model, DepreciationRule):
        return {"yearly_loss": float(1 - np.exp(model.log_retention_))}
    return {}


def select_model(cv: dict) -> str:
    """Walk from simple to complex; a challenger must win by more than one CV std."""
    best = next(iter(cv))
    for name in list(cv)[1:]:
        if cv[best]["mae_mean"] - cv[name]["mae_mean"] > cv[best]["mae_std"]:
            best = name
    return best


def calibrate(model, train: pd.DataFrame, cfg: Settings) -> dict[str, float]:
    """Cross-conformal half-widths on log(price), per vehicle type, from training rows only."""
    out_of_fold = np.empty(len(train))
    folds = KFold(cfg.conformal_splits, shuffle=True, random_state=cfg.seed)
    for fit_idx, val_idx in folds.split(train):
        fit = train.iloc[fit_idx]
        fitted = clone(model).fit(fit[MODEL_COLUMNS], fit[TARGET].to_numpy())
        out_of_fold[val_idx] = point_predict(fitted, train.iloc[val_idx])
    scores = np.abs(np.log(train[TARGET].to_numpy() / out_of_fold))
    widths = {}
    for segment in sorted(train["Vehicle_Type"].unique()):
        part = np.sort(scores[(train["Vehicle_Type"] == segment).to_numpy()])
        rank = int(np.ceil((len(part) + 1) * cfg.interval_level))
        widths[segment] = float(part[min(rank, len(part)) - 1])
    return widths


def permutation_importance(model, train: pd.DataFrame, cfg: Settings) -> dict:
    """MAE increase when one column is shuffled in the held-out folds of the training set."""
    rng = np.random.default_rng(cfg.seed)
    columns = [*EXPLAINED, "Vehicle_Type"]
    increases: dict[str, list[float]] = {c: [] for c in columns}
    folds = KFold(cfg.cv_splits, shuffle=True, random_state=cfg.seed)
    for fit_idx, val_idx in folds.split(train):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        fitted = clone(model).fit(fit[MODEL_COLUMNS], fit[TARGET].to_numpy())
        base = np.abs(point_predict(fitted, val) - val[TARGET]).mean()
        for column in columns:
            for _ in range(cfg.permutation_repeats):
                shuffled = val.copy()
                shuffled[column] = rng.permutation(val[column].to_numpy())
                error = np.abs(point_predict(fitted, shuffled) - val[TARGET]).mean()
                increases[column].append(float(error - base))
    return {c: {"mean": float(np.mean(v)), "std": float(np.std(v))} for c, v in increases.items()}


def training_domain(train: pd.DataFrame) -> dict:
    numeric, categories = {}, {}
    for segment, part in train.groupby("Vehicle_Type"):
        numeric[segment] = {
            c: [float(part[c].min()), float(part[c].max())]
            for c in ("Year", "Present_Price", "Driven_kms", "Owner")
        }
        categories[segment] = {
            c: {str(k): int(v) for k, v in part[c].value_counts().items()}
            for c in ("Fuel_Type", "Selling_type", "Transmission")
        }
    return {"numeric": numeric, "categories": categories, "names": sorted(set(train["Car_Name"]))}


def reference_vehicles(train: pd.DataFrame) -> dict:
    """Typical vehicle per type: median of numbers, most frequent category."""
    out = {}
    for segment, part in train.groupby("Vehicle_Type"):
        out[segment] = {
            "Present_Price": float(part["Present_Price"].median()),
            "Year": int(part["Year"].median()),
            "Driven_kms": float(part["Driven_kms"].median()),
            "Owner": int(part["Owner"].median()),
            **{c: str(part[c].mode()[0]) for c in ("Fuel_Type", "Selling_type", "Transmission")},
        }
    return out


def evaluate_on_test(models: dict, name: str, widths: dict, test: pd.DataFrame, cfg) -> dict:
    """Single use of the test set: chosen model, two reference models, interval coverage."""
    y = test[TARGET].to_numpy()
    preds = {n: point_predict(m, test) for n, m in models.items()}
    low, high = interval(preds[name], test["Vehicle_Type"], widths)
    inside = (y >= low) & (y <= high)
    segments = {}
    for segment in sorted(test["Vehicle_Type"].unique()):
        mask = (test["Vehicle_Type"] == segment).to_numpy()
        segments[segment] = {
            "rows": int(mask.sum()),
            **evaluate.regression_metrics(y[mask], preds[name][mask]),
            "coverage": float(inside[mask].mean()),
        }
    worst = test.assign(predicted=preds[name], lower=low, upper=high)
    worst["absolute_error"] = np.abs(worst["predicted"] - worst[TARGET])
    worst = worst.nlargest(10, "absolute_error").round(4)
    return {
        "rows": len(test),
        "models": {n: evaluate.regression_metrics(y, p) for n, p in preds.items()},
        "ci95": evaluate.bootstrap_ci(y, preds[name], cfg.bootstrap, cfg.seed),
        "coverage": float(inside.mean()),
        "median_interval_ratio": float(np.median(high / low)),
        "segments": segments,
        "worst_errors": worst.to_dict("records"),
    }


def build(
    dataset: Dataset, cfg: Settings, forced_model: str | None = None
) -> tuple[object, dict, dict, pd.DataFrame]:
    """Run the full study. Returns the fitted model, metadata, metrics and the test table."""
    train, test = train_test_split(
        dataset.frame,
        test_size=cfg.test_size,
        random_state=cfg.seed,
        stratify=dataset.frame["Vehicle_Type"],
    )
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    models = candidates(dataset.reference_year, cfg)
    random, grouped = list(random_folds(train, cfg)), list(grouped_folds(train, cfg))

    logger.info("Cross-validating %d models on %d rows", len(models), len(train))
    cv = cross_validate(models, train, random, cfg.n_jobs)
    chosen_by_rule = select_model(cv)
    selected = forced_model or chosen_by_rule
    logger.info("Selection rule: %s. Model kept: %s", chosen_by_rule, selected)

    ablation = {
        "log_ridge": models["log_ridge"],
        "log_ridge_with_name": with_name_encoding(dataset.reference_year),
    }
    # Sensitivity to the most extreme distances: same study without them, nothing is deleted.
    calm = train[train["Driven_kms"] <= 200_000].reset_index(drop=True)

    model = clone(models[selected]).fit(train[MODEL_COLUMNS], train[TARGET].to_numpy())
    widths = calibrate(models[selected], train, cfg)
    references = {
        n: clone(models[n]).fit(train[MODEL_COLUMNS], train[TARGET].to_numpy()) for n in BASELINES
    }
    result = evaluate_on_test({**references, selected: model}, selected, widths, test, cfg)

    final, dummy = result["models"][selected], result["models"]["dummy_median"]
    gain = 1 - final["mae"] / dummy["mae"]
    metrics = {
        "unit": UNIT,
        "seed": cfg.seed,
        "data": {
            "sha256": dataset.sha256,
            "rows_raw": dataset.rows_raw,
            "duplicates_removed": dataset.duplicates_removed,
            "rows_used": len(dataset.frame),
            "rows_train": len(train),
            "rows_test": len(test),
            "reference_year": dataset.reference_year,
            "segments": {
                k: int(v) for k, v in dataset.frame["Vehicle_Type"].value_counts().items()
            },
        },
        "selected_model": selected,
        "selection": {
            "rule": "a more complex model must win by more than one CV standard deviation",
            "chosen_by_rule": chosen_by_rule,
            "forced": forced_model is not None,
            "share_of_folds_better_than_selected": fold_wins(cv, selected),
        },
        "model_parameters": model_parameters(model),
        "cv_random": cv,
        "cv_grouped_by_name": cross_validate(models, train, grouped, cfg.n_jobs),
        "name_ablation": {
            "random": cross_validate(ablation, train, random, cfg.n_jobs),
            "grouped": cross_validate(ablation, train, grouped, cfg.n_jobs),
        },
        "without_extreme_kms": {
            "rows_excluded": len(train) - len(calm),
            **cross_validate(
                {selected: models[selected]}, calm, list(random_folds(calm, cfg)), cfg.n_jobs
            )[selected],
        },
        "interval": {"level": cfg.interval_level, "half_width_log": widths},
        "permutation_importance": permutation_importance(models[selected], train, cfg),
        "test": result,
        "success_criteria": {
            "gain_vs_dummy": gain,
            "gain_vs_dummy_ok": bool(gain >= MIN_GAIN_VS_DUMMY),
            "beats_business_rule": bool(
                final["mae"] < result["models"]["depreciation_rule"]["mae"]
            ),
            "coverage_ok": bool(
                abs(result["coverage"] - cfg.interval_level) <= COVERAGE_TOLERANCE + 1e-9
            ),
        },
    }
    metadata = {
        "model_name": selected,
        "model_parameters": metrics["model_parameters"],
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": cfg.seed,
        "versions": {"python": platform.python_version()}
        | {p: version(p) for p in ("scikit-learn", "numpy", "pandas", "joblib")},
        "data_sha256": dataset.sha256,
        "schema": {c: str(t) for c, t in train[[*MODEL_COLUMNS, TARGET]].dtypes.items()},
        "reference_year": dataset.reference_year,
        "interval": metrics["interval"],
        "test_metrics": {**final, "coverage": result["coverage"], "rows": len(test)},
        "domain": training_domain(train),
        "reference_vehicle": reference_vehicles(train),
        "drift_reference": monitoring.drift_reference(train),
        "training_row_hashes": row_hashes(train),
    }
    return model, metadata, metrics, test


def save_model(model, metadata: dict, directory: Path) -> None:
    """Write the model, then its metadata with the fingerprint of the model file."""
    directory.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    joblib.dump({"model": model}, buffer, compress=3)
    digest = hashlib.sha256(buffer.getvalue()).hexdigest()
    metadata["model_sha256"] = digest
    metadata["model_version"] = f"{metadata['trained_at'][:10].replace('-', '')}-{digest[:8]}"
    (directory / MODEL_FILE).write_bytes(buffer.getvalue())
    (directory / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def compare_with_current(model, test: pd.DataFrame, directory: Path, cfg: Settings) -> dict:
    """Decide on promotion using only rows that neither model saw in training."""
    try:
        current = Predictor.load(directory)
    except ModelUnavailableError as exc:
        return {"promote": True, "reason": f"no usable current model ({exc})"}
    seen = set(current.metadata["training_row_hashes"])
    fresh = test[[h not in seen for h in row_hashes(test)]]
    if len(fresh) < cfg.min_comparison_rows:
        return {
            "promote": False,
            "reason": f"only {len(fresh)} rows unseen by both models, "
            f"{cfg.min_comparison_rows} needed",
        }
    y = fresh[TARGET].to_numpy()
    new = float(np.abs(point_predict(model, fresh) - y).mean())
    old = float(np.abs(point_predict(current.model, fresh) - y).mean())
    return {
        "promote": new <= old + 1e-9,
        "reason": f"MAE on {len(fresh)} shared unseen rows: new {new:.4f}, current {old:.4f}",
    }


def save_figures(metrics: dict, dataset: Dataset, test: pd.DataFrame, predictor, out: Path) -> None:
    scored = predictor.predict_clean(test)
    figures = {
        "model_comparison": evaluate.fig_model_comparison(
            metrics["cv_random"], metrics["selected_model"]
        ),
        "test_predictions": evaluate.fig_predictions(
            test, test[TARGET], scored["estimate"], scored["lower"], scored["upper"]
        ),
        "permutation_importance": evaluate.fig_importance(metrics["permutation_importance"]),
        "price_vs_new": evaluate.fig_price_vs_new(dataset.frame),
        "retention_by_age": evaluate.fig_retention(dataset.frame, dataset.reference_year),
    }
    for name, figure in figures.items():
        evaluate.save_figure(figure, out / f"{name}.png")


def run(
    data: Path, models: Path, reports: Path, cfg: Settings, forced_model: str | None = None
) -> dict:
    """Train on `data`; replace the current model only if the new one is at least as good."""
    dataset = load_training_data(data)
    model, metadata, metrics, test = build(dataset, cfg, forced_model)
    decision = compare_with_current(model, test, models, cfg)
    if decision["promote"]:
        target, report_dir = models, reports
    else:
        target = report_dir = models / "candidate"
    save_model(model, metadata, target)
    report_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    (report_dir / "metrics.json").write_text(text, encoding="utf-8")
    save_figures(metrics, dataset, test, Predictor.load(target), report_dir / "figures")
    logger.info("%s: %s", "Promoted" if decision["promote"] else "NOT promoted", decision["reason"])
    return {"decision": decision, "metrics": metrics, "directory": target}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the used vehicle price model")
    parser.add_argument("--data", type=Path, default=RAW_CSV, help="labelled CSV, same schema")
    parser.add_argument("--models", type=Path, default=model_dir())
    parser.add_argument("--reports", type=Path, default=REPORTS_DIR)
    parser.add_argument(
        "--model",
        choices=list(candidates(0, Settings())),
        help="keep this model instead of the one given by the selection rule",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        outcome = run(args.data, args.models, args.reports, Settings(), args.model)
    except (SchemaError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 2
    test = outcome["metrics"]["test"]
    name = outcome["metrics"]["selected_model"]
    logger.info("Test MAE of %s: %.3f %s", name, test["models"][name]["mae"], UNIT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
