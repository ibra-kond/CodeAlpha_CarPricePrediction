"""Loading and validation of vehicle data. Invalid input gives an explicit message."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SEGMENTS, TARGET
from .messages import message

logger = logging.getLogger(__name__)

ALIASES = {
    "car_name": "Car_Name",
    "year": "Year",
    "selling_price": "Selling_Price",
    "present_price": "Present_Price",
    "driven_kms": "Driven_kms",
    "kms_driven": "Driven_kms",
    "fuel_type": "Fuel_Type",
    "selling_type": "Selling_type",
    "seller_type": "Selling_type",
    "transmission": "Transmission",
    "owner": "Owner",
    "vehicle_type": "Vehicle_Type",
}
FEATURES = [
    "Car_Name",
    "Year",
    "Present_Price",
    "Driven_kms",
    "Fuel_Type",
    "Selling_type",
    "Transmission",
    "Owner",
]
OPTIONAL = ["Vehicle_Type"]


@dataclass(frozen=True)
class NumericRule:
    """Hard plausibility bounds: outside, the value is an error, not just unusual."""

    low: float
    high: float
    integer: bool = False
    exclusive_low: bool = False


NUMERIC_RULES = {
    "Year": NumericRule(1950, 2035, integer=True),
    "Present_Price": NumericRule(0, 1000, exclusive_low=True),
    "Driven_kms": NumericRule(0, 2_000_000),
    "Owner": NumericRule(0, 10, integer=True),
    TARGET: NumericRule(0, 1000, exclusive_low=True),
}
CATEGORIES = {
    "Fuel_Type": ("Petrol", "Diesel", "CNG"),
    "Selling_type": ("Dealer", "Individual"),
    "Transmission": ("Manual", "Automatic"),
    "Vehicle_Type": SEGMENTS,
}

# The source has no vehicle type column. Car names carry the model only ("ritz"), while
# two-wheelers mostly carry the brand ("Bajaj Pulsar 150"), so the type is read from the name.
_TWO_WHEELER = re.compile(
    r"^(royal enfield|um |ktm|bajaj|hyosung|mahindra mojo|hero|tvs|yamaha|activa|suzuki access"
    r"|honda (cb|activa|karizma|dream))"
)
_CARS = frozenset(
    """800|alto 800|alto k10|amaze|baleno|brio|camry|ciaz|city|corolla|corolla altis|creta|dzire
    |elantra|eon|ertiga|etios cross|etios g|etios gd|etios liva|fortuner|grand i10|i10|i20|ignis
    |innova|jazz|land cruiser|omni|ritz|s cross|swift|sx4|verna|vitara brezza|wagon r|xcent
    """.replace("\n", "")
    .replace("    ", "")
    .split("|")
)


class SchemaError(ValueError):
    """The file or record does not match the expected schema."""


def normalise_name(name: object) -> str:
    """Lower-case and collapse spaces, so 'Yamaha FZ  v 2.0' has a single spelling."""
    return re.sub(r"\s+", " ", str(name)).strip().lower()


def infer_vehicle_type(name: object) -> str | None:
    """Vehicle type from the model name, or None when the name is not recognised."""
    clean = normalise_name(name)
    if _TWO_WHEELER.match(clean):
        return "two_wheeler"
    return "car" if clean in _CARS else None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonicalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename known column variants; ignore unrelated columns."""
    mapping = {c: ALIASES[k] for c in df.columns if (k := str(c).strip().lower()) in ALIASES}
    renamed = df.rename(columns=mapping)[list(mapping.values())]
    if renamed.columns.duplicated().any():
        twice = sorted(set(renamed.columns[renamed.columns.duplicated()]))
        raise SchemaError(f"Several columns have the same meaning: {', '.join(twice)}.")
    return renamed


def check_columns(df: pd.DataFrame, require_target: bool) -> None:
    needed = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SchemaError(
            f"Missing column(s): {', '.join(missing)}. Expected: {', '.join(needed)}."
        )
    if df.empty:
        raise SchemaError("The file has no data row.")


def _clean_numeric(column: str, value: object, lang: str) -> tuple[float | None, str | None]:
    rule = NUMERIC_RULES[column]
    if value is None or pd.isna(value):
        return None, message("missing", lang, column)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, message("not_number", lang, column, value=value)
    if not np.isfinite(number):
        return None, message("not_number", lang, column, value=value)
    if rule.integer and number != int(number):
        return None, message("not_integer", lang, column, value=number)
    too_low = number <= rule.low if rule.exclusive_low else number < rule.low
    if too_low or number > rule.high:
        sign = ">" if rule.exclusive_low else ">="
        bounds = {"sign": sign, "low": rule.low, "high": rule.high}
        return None, message("bounds", lang, column, value=number, **bounds)
    return (int(number) if rule.integer else number), None


def _clean_category(column: str, value: object, lang: str) -> tuple[str | None, str | None]:
    if value is None or pd.isna(value) or not str(value).strip():
        return None, message("missing", lang, column)
    allowed = {c.lower(): c for c in CATEGORIES[column]}
    key = re.sub(r"[\s-]+", "_" if column == "Vehicle_Type" else " ", str(value).strip().lower())
    if key not in allowed:
        expected = " / ".join(CATEGORIES[column])
        return None, message("category", lang, column, value=value, expected=expected)
    return allowed[key], None


def clean_record(row: dict, require_target: bool, lang: str = "en") -> tuple[dict, list[str]]:
    """Validate one record. Returns the cleaned record and its error messages."""
    out: dict = {}
    errors: list[str] = []

    def keep(column: str, cleaned: tuple) -> None:
        out[column], error = cleaned
        if error:
            errors.append(error)

    name = row.get("Car_Name")
    if name is None or pd.isna(name) or not str(name).strip():
        errors.append(message("missing", lang, "Car_Name"))
    else:
        out["Car_Name"] = normalise_name(name)
    for column in ["Year", "Present_Price", "Driven_kms", "Owner"] + [TARGET] * require_target:
        keep(column, _clean_numeric(column, row.get(column), lang))
    for column in ("Fuel_Type", "Selling_type", "Transmission"):
        keep(column, _clean_category(column, row.get(column), lang))

    given = row.get("Vehicle_Type")
    if given is not None and not pd.isna(given) and str(given).strip():
        keep("Vehicle_Type", _clean_category("Vehicle_Type", given, lang))
    elif "Car_Name" in out:
        out["Vehicle_Type"] = infer_vehicle_type(out["Car_Name"])
        if out["Vehicle_Type"] is None:
            expected = " / ".join(SEGMENTS)
            errors.append(
                message(
                    "type_unknown", lang, "Vehicle_Type", value=out["Car_Name"], expected=expected
                )
            )
    return out, errors


def validate_frame(
    df: pd.DataFrame, require_target: bool = False, lang: str = "en"
) -> tuple[pd.DataFrame, dict[int, list[str]]]:
    """Validate a table. Returns valid rows (original index kept) and errors by index."""
    df = canonicalise_columns(df)
    check_columns(df, require_target)
    good, errors = {}, {}
    for index, row in zip(df.index, df.to_dict("records"), strict=True):
        record, problems = clean_record(row, require_target, lang)
        if problems:
            errors[index] = problems
        else:
            good[index] = record
    columns = FEATURES + OPTIONAL + ([TARGET] if require_target else [])
    clean = pd.DataFrame.from_dict(good, orient="index", columns=columns)
    if not clean.empty:
        clean = clean.astype({"Year": int, "Owner": int})
    return clean, errors


def read_csv(source) -> pd.DataFrame:
    try:
        return pd.read_csv(source)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise SchemaError(f"The file is not a readable CSV: {exc}") from exc


@dataclass(frozen=True)
class Dataset:
    """Training table after validation and removal of exact duplicates."""

    frame: pd.DataFrame
    rows_raw: int
    duplicates_removed: int
    reference_year: int
    sha256: str


def load_training_data(path: Path) -> Dataset:
    """Load a labelled CSV. Any invalid row stops the training."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}. See 'Data' in README.md.")
    raw = read_csv(path)
    clean, errors = validate_frame(raw, require_target=True)
    if errors:
        shown = [f"line {i + 2}: {'; '.join(e)}" for i, e in list(errors.items())[:10]]
        raise SchemaError(f"{len(errors)} invalid row(s) in {path.name}:\n" + "\n".join(shown))
    # Identical rows could land on both sides of the split and leak the answer.
    frame = clean.drop_duplicates().reset_index(drop=True)
    removed = len(clean) - len(frame)
    logger.info("Loaded %d rows, removed %d exact duplicate(s)", len(clean), removed)
    return Dataset(frame, len(clean), removed, int(frame["Year"].max()), sha256_file(path))


def row_hashes(frame: pd.DataFrame) -> list[str]:
    """Stable fingerprint of each row, used to know which rows a model has already seen."""
    columns = [*FEATURES, TARGET]
    return [
        hashlib.sha256("|".join(str(v) for v in row).encode()).hexdigest()[:16]
        for row in frame[columns].itertuples(index=False)
    ]
