"""Inference. The API, the application and the reports all go through this module."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import INR_PER_UNIT, MIN_CATEGORY_SUPPORT, UNIT, UNIT_NOTE, model_dir
from .data import FEATURES, OPTIONAL, SchemaError, clean_record, validate_frame
from .messages import message

logger = logging.getLogger(__name__)

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
MODEL_COLUMNS = FEATURES + OPTIONAL
EXPLAINED = [
    "Present_Price",
    "Year",
    "Driven_kms",
    "Fuel_Type",
    "Selling_type",
    "Transmission",
    "Owner",
]
# Smallest price in the unit of the data; protects ratios if a linear model goes negative.
FLOOR = 0.01


class ModelUnavailableError(RuntimeError):
    """The model files are missing or damaged."""


@dataclass(frozen=True)
class Prediction:
    """Point estimate with its 80 % interval, in lakh INR."""

    estimate: float
    lower: float
    upper: float
    vehicle_type: str
    unit: str = UNIT
    model_version: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self) | {"estimate_inr": round(self.estimate * INR_PER_UNIT)}


@dataclass(frozen=True)
class Factor:
    """Effect of one characteristic compared with a typical vehicle of the same type."""

    feature: str
    value: object
    reference: object
    effect: float


def point_predict(model, X: pd.DataFrame) -> np.ndarray:
    """Model output, kept strictly positive."""
    return np.maximum(np.asarray(model.predict(X[MODEL_COLUMNS]), float), FLOOR)


def interval(pred: np.ndarray, segments: pd.Series, half_width: dict[str, float]):
    """Multiplicative conformal interval: [pred / exp(q), pred * exp(q)], q per vehicle type."""
    q = segments.map(half_width).to_numpy(float)
    return pred * np.exp(-q), pred * np.exp(q)


def domain_warnings(record: dict, domain: dict, lang: str = "en") -> list[str]:
    """Explain why a valid record is outside what the model has seen in training."""
    segment = record["Vehicle_Type"]
    messages = []
    for column, (low, high) in domain["numeric"][segment].items():
        value = record[column]
        if not low <= value <= high:
            limits = {"value": value, "low": low, "high": high}
            messages.append(message("range", lang, column, segment, **limits))
    for column, counts in domain["categories"][segment].items():
        support = counts.get(str(record[column]), 0)
        if support < MIN_CATEGORY_SUPPORT:
            messages.append(
                message("rare", lang, column, segment, value=record[column], count=support)
            )
    if record["Car_Name"] not in domain["names"]:
        messages.append(message("name_unseen", lang, value=record["Car_Name"]))
    return messages


class Predictor:
    """A trained model with its interval, validity domain and metadata."""

    def __init__(self, artifact: dict, metadata: dict):
        self.model = artifact["model"]
        self.metadata = metadata

    @classmethod
    def load(cls, directory: Path | None = None) -> Predictor:
        directory = Path(directory or model_dir())
        model_path, meta_path = directory / MODEL_FILE, directory / METADATA_FILE
        if not model_path.is_file() or not meta_path.is_file():
            raise ModelUnavailableError(f"No trained model in {directory}. Run `make train`.")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        content = model_path.read_bytes()
        # joblib executes code when loading: refuse a file that is not the one we trained.
        if hashlib.sha256(content).hexdigest() != metadata["model_sha256"]:
            raise ModelUnavailableError(f"{model_path.name} does not match its metadata.")
        if metadata["versions"]["scikit-learn"] != sklearn.__version__:
            logger.warning(
                "Model trained with scikit-learn %s, running %s: retrain or reinstall.",
                metadata["versions"]["scikit-learn"],
                sklearn.__version__,
            )
        return cls(joblib.load(model_path), metadata)

    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    def predict_clean(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Estimates and intervals for rows that already passed validation."""
        pred = point_predict(self.model, frame)
        low, high = interval(
            pred, frame["Vehicle_Type"], self.metadata["interval"]["half_width_log"]
        )
        return pd.DataFrame({"estimate": pred, "lower": low, "upper": high}, index=frame.index)

    def _clean(self, record: dict, lang: str = "en") -> dict:
        clean, errors = clean_record(record, require_target=False, lang=lang)
        if errors:
            raise SchemaError("; ".join(errors))
        return clean

    def predict_one(self, record: dict, lang: str = "en") -> Prediction:
        """Estimate one vehicle. Raises SchemaError when the record is invalid."""
        clean = self._clean(record, lang)
        row = self.predict_clean(pd.DataFrame([clean])).iloc[0]
        return Prediction(
            estimate=float(row["estimate"]),
            lower=float(row["lower"]),
            upper=float(row["upper"]),
            vehicle_type=clean["Vehicle_Type"],
            model_version=self.version,
            warnings=domain_warnings(clean, self.metadata["domain"], lang),
        )

    def predict_table(self, raw: pd.DataFrame, lang: str = "en") -> pd.DataFrame:
        """Estimate a table. Invalid rows get an `error` message instead of a price."""
        clean, errors = validate_frame(raw, require_target=False, lang=lang)
        out = raw.copy()
        for column in ("estimate", "lower", "upper"):
            out[column] = np.nan
        out["warnings"], out["error"] = "", ""
        if not clean.empty:
            result = self.predict_clean(clean)
            out.loc[clean.index, ["estimate", "lower", "upper"]] = result.round(3)
            notes = [
                " ".join(domain_warnings(r, self.metadata["domain"], lang))
                for r in clean.to_dict("records")
            ]
            out.loc[clean.index, "warnings"] = notes
        for index, problems in errors.items():
            out.loc[index, "error"] = "; ".join(problems)
        return out

    def explain(self, record: dict) -> list[Factor]:
        """Change one characteristic at a time to its typical value and compare the estimates."""
        clean = self._clean(record)
        reference = self.metadata["reference_vehicle"][clean["Vehicle_Type"]]
        rows = [clean] + [clean | {c: reference[c]} for c in EXPLAINED]
        pred = point_predict(self.model, pd.DataFrame(rows))
        factors = [
            Factor(c, clean[c], reference[c], float(pred[0] - p))
            for c, p in zip(EXPLAINED, pred[1:], strict=True)
        ]
        return sorted(factors, key=lambda f: -abs(f.effect))

    def info(self) -> dict:
        """Public description of the model: metrics, date and validity domain."""
        meta = self.metadata
        return {
            "model_version": meta["model_version"],
            "model_name": meta["model_name"],
            "model_parameters": meta["model_parameters"],
            "trained_at": meta["trained_at"],
            "reference_year": meta["reference_year"],
            "unit": UNIT,
            "unit_note": UNIT_NOTE,
            "interval_level": meta["interval"]["level"],
            "test_metrics": meta["test_metrics"],
            "validity_domain": {k: meta["domain"][k] for k in ("numeric", "categories")},
            "limits": "Educational model trained on about 300 old listings. Not for real pricing.",
        }
