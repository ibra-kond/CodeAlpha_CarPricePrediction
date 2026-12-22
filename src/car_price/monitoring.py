"""Prediction log and input drift report."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT
from .predict import ModelUnavailableError, Prediction, Predictor

logger = logging.getLogger(__name__)

NUMERIC = ["Year", "Present_Price", "Driven_kms", "Owner"]
CATEGORICAL = ["Fuel_Type", "Selling_type", "Transmission", "Vehicle_Type"]

# Usual reading of the Population Stability Index.
PSI_WATCH, PSI_ALERT = 0.10, 0.25
# Below this volume the index mostly measures sampling noise.
MIN_ROWS = 100


def logging_enabled() -> bool:
    return os.environ.get("PREDICTION_LOG_ENABLED", "true").strip().lower() in {"1", "true", "yes"}


def log_path() -> Path:
    return Path(os.environ.get("PREDICTION_LOG_PATH", ROOT / "logs" / "predictions.jsonl"))


def log_prediction(record: dict, prediction: Prediction) -> None:
    """Append model inputs and output. The free-text vehicle name is never written."""
    if not logging_enabled():
        return
    entry = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_version": prediction.model_version,
        **{c: record[c] for c in NUMERIC + CATEGORICAL if c != "Vehicle_Type"},
        "Vehicle_Type": prediction.vehicle_type,
        "estimate": round(prediction.estimate, 4),
        "n_warnings": len(prediction.warnings),
    }
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
    except OSError as exc:  # a full or read-only disk must not break the service
        logger.warning("Prediction not logged: %s", exc)


def _shares(values: pd.Series, edges: list[float]) -> list[float]:
    counts = np.bincount(
        np.searchsorted(edges, values.to_numpy(float), side="left"), minlength=len(edges) + 1
    )
    return [float(c) for c in counts / counts.sum()]


def drift_reference(frame: pd.DataFrame) -> dict:
    """Training distribution: quintile bins for numbers, shares for categories."""
    reference: dict = {"numeric": {}, "categorical": {}}
    for column in NUMERIC:
        edges = sorted({float(q) for q in frame[column].quantile([0.2, 0.4, 0.6, 0.8])})
        reference["numeric"][column] = {"edges": edges, "shares": _shares(frame[column], edges)}
    for column in CATEGORICAL:
        shares = frame[column].value_counts(normalize=True)
        reference["categorical"][column] = {str(k): float(v) for k, v in shares.items()}
    return reference


def psi(expected: list[float], actual: list[float]) -> float:
    """Population Stability Index; empty bins are floored to keep the logarithm finite."""
    e, a = np.clip(expected, 1e-3, None), np.clip(actual, 1e-3, None)
    return float(((a - e) * np.log(a / e)).sum())


def _status(value: float) -> str:
    return "alert" if value >= PSI_ALERT else "watch" if value >= PSI_WATCH else "stable"


def drift_report(recent: pd.DataFrame, reference: dict) -> dict:
    """Compare recent inputs with the training distribution."""
    if len(recent) < MIN_ROWS:
        return {
            "status": "insufficient_data",
            "rows": len(recent),
            "message": f"At least {MIN_ROWS} predictions are needed for a reliable index.",
            "features": {},
        }
    features = {}
    for column, ref in reference["numeric"].items():
        value = psi(ref["shares"], _shares(recent[column], ref["edges"]))
        features[column] = {"psi": round(value, 4), "status": _status(value)}
    for column, ref in reference["categorical"].items():
        actual = recent[column].astype(str).value_counts(normalize=True)
        keys = sorted(set(ref) | set(actual.index))
        value = psi([ref.get(k, 0.0) for k in keys], [float(actual.get(k, 0.0)) for k in keys])
        features[column] = {"psi": round(value, 4), "status": _status(value)}
    order = ["stable", "watch", "alert"]
    worst = max((f["status"] for f in features.values()), key=order.index)
    return {
        "status": worst,
        "rows": len(recent),
        "thresholds": {"watch": PSI_WATCH, "alert": PSI_ALERT},
        "features": features,
    }


def main(argv: list[str] | None = None) -> int:
    """Print the drift report. Exit code 1 on alert, so a scheduler can react."""
    parser = argparse.ArgumentParser(description="Input drift report")
    parser.add_argument("--log", type=Path, default=log_path(), help="JSONL prediction log")
    parser.add_argument("--last", type=int, default=1000, help="number of recent rows compared")
    args = parser.parse_args(argv)
    if not args.log.is_file():
        print(f"No prediction log at {args.log}", file=sys.stderr)
        return 2
    try:
        predictor = Predictor.load()
    except ModelUnavailableError as exc:
        print(exc, file=sys.stderr)
        return 2
    recent = pd.read_json(args.log, lines=True).tail(args.last)
    report = drift_report(recent, predictor.metadata["drift_reference"])
    print(json.dumps(report, indent=2))
    return 1 if report["status"] == "alert" else 0


if __name__ == "__main__":
    raise SystemExit(main())
