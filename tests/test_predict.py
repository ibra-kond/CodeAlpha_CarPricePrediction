"""Tests on the model stored in the repository."""

import math
import shutil

import pandas as pd
import pytest

from car_price.config import model_dir
from car_price.data import SchemaError
from car_price.predict import ModelUnavailableError, Predictor


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    return Predictor.load()


def test_prediction_is_finite_and_ordered(predictor, valid_record):
    result = predictor.predict_one(valid_record)
    assert all(math.isfinite(v) for v in (result.lower, result.estimate, result.upper))
    assert 0 < result.lower < result.estimate < result.upper
    assert result.warnings == []


def test_unknown_category_is_refused(predictor, valid_record):
    with pytest.raises(SchemaError, match="Fuel_Type"):
        predictor.predict_one(valid_record | {"Fuel_Type": "Steam"})


def test_out_of_domain_value_gives_a_warning(predictor, valid_record):
    result = predictor.predict_one(valid_record | {"Present_Price": 500})
    assert any("outside the training range" in w for w in result.warnings)


def test_unknown_name_and_rare_fuel_give_warnings(predictor, valid_record):
    record = valid_record | {"Car_Name": "zebra", "Vehicle_Type": "car", "Fuel_Type": "CNG"}
    text = " ".join(predictor.predict_one(record).warnings)
    assert "zebra" in text
    assert "CNG" in text


def test_table_reports_errors_by_row(predictor, valid_record):
    table = pd.DataFrame([valid_record, valid_record | {"Year": "old"}])
    out = predictor.predict_table(table)
    assert out.loc[0, "error"] == "" and out.loc[0, "estimate"] > 0
    assert "Year" in out.loc[1, "error"] and math.isnan(out.loc[1, "estimate"])


def test_table_and_single_prediction_agree(predictor, valid_record):
    single = predictor.predict_one(valid_record).estimate
    table = predictor.predict_table(pd.DataFrame([valid_record]))
    assert table.loc[0, "estimate"] == pytest.approx(single, abs=1e-3)


def test_explanation_goes_in_the_expected_direction(predictor, valid_record):
    effects = {f.feature: f.effect for f in predictor.explain(valid_record | {"Year": 2006})}
    assert effects["Year"] < 0


def test_missing_or_altered_model_is_refused(tmp_path):
    with pytest.raises(ModelUnavailableError, match="No trained model"):
        Predictor.load(tmp_path)
    for name in ("model.joblib", "metadata.json"):
        shutil.copy(model_dir() / name, tmp_path / name)
    with (tmp_path / "model.joblib").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(ModelUnavailableError, match="does not match"):
        Predictor.load(tmp_path)
