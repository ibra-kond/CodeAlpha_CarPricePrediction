import pandas as pd
import pytest

from car_price.config import RAW_CSV
from car_price.data import (
    SchemaError,
    clean_record,
    infer_vehicle_type,
    load_training_data,
    read_csv,
    validate_frame,
)


def test_valid_record_is_normalised(valid_record):
    clean, errors = clean_record(valid_record | {"Car_Name": "  SWIFT "}, require_target=False)
    assert errors == []
    assert clean["Car_Name"] == "swift"
    assert clean["Vehicle_Type"] == "car"


@pytest.mark.parametrize(
    ("change", "word"),
    [
        ({"Year": 1890}, "Year"),
        ({"Year": 2014.5}, "whole number"),
        ({"Present_Price": 0}, "Present_Price"),
        ({"Driven_kms": -1}, "Driven_kms"),
        ({"Driven_kms": "many"}, "not a number"),
        ({"Fuel_Type": "Steam"}, "Fuel_Type"),
        ({"Transmission": None}, "missing"),
        ({"Car_Name": ""}, "Car_Name"),
        ({"Car_Name": "zebra 9000"}, "Vehicle_Type"),
    ],
)
def test_invalid_record_has_clear_error(valid_record, change, word):
    _, errors = clean_record(valid_record | change, require_target=False)
    assert len(errors) == 1
    assert word in errors[0]


def test_errors_exist_in_french(valid_record):
    _, errors = clean_record(valid_record | {"Year": 1890}, require_target=False, lang="fr")
    assert "doit être" in errors[0]


def test_column_aliases_are_accepted(valid_record):
    frame = pd.DataFrame([valid_record]).rename(
        columns={"Driven_kms": "Kms_Driven", "Selling_type": "Seller_Type"}
    )
    clean, errors = validate_frame(frame)
    assert not errors
    assert clean.loc[0, "Driven_kms"] == 42450


def test_missing_and_ambiguous_columns_are_rejected(valid_record):
    frame = pd.DataFrame([valid_record])
    with pytest.raises(SchemaError, match="Missing column"):
        validate_frame(frame.drop(columns="Year"))
    with pytest.raises(SchemaError, match="same meaning"):
        validate_frame(frame.assign(Kms_Driven=1))


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(SchemaError, match="readable CSV"):
        read_csv(path)


def test_training_stops_on_invalid_row(artificial_csv, tmp_path):
    frame = pd.read_csv(artificial_csv)
    frame.loc[3, "Selling_Price"] = -5
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(SchemaError, match="line 5"):
        load_training_data(path)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Royal Enfield Classic 350", "two_wheeler"),
        ("Honda CB Shine", "two_wheeler"),
        ("Activa 3g", "two_wheeler"),
        ("800", "car"),
        ("land cruiser", "car"),
        ("honda civic", None),
    ],
)
def test_vehicle_type_from_name(name, expected):
    assert infer_vehicle_type(name) == expected


def test_real_source_file():
    dataset = load_training_data(RAW_CSV)
    assert dataset.rows_raw == 301
    assert dataset.duplicates_removed == 2
    assert dataset.reference_year == 2018
    assert (dataset.frame["Selling_Price"] <= dataset.frame["Present_Price"]).all()
