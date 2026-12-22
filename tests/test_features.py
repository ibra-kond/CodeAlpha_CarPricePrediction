import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from car_price.config import Settings
from car_price.data import load_training_data
from car_price.features import DepreciationRule, VehicleFeatures, candidates
from car_price.predict import MODEL_COLUMNS


def test_age_uses_the_frozen_year():
    frame = pd.DataFrame({"Year": [2010, 2025], "Present_Price": [1.0, 1.0], "Driven_kms": [0, 1]})
    out = VehicleFeatures(reference_year=2018).fit_transform(frame)
    assert out["age"].tolist() == [8, 0]
    assert out["log_kms"].iloc[0] == 0


def test_depreciation_rule_recovers_a_known_rate():
    years = np.arange(2005, 2018)
    X = pd.DataFrame({"Year": years, "Present_Price": 10.0})
    y = 10 * 0.9 ** (2018 - years)
    rule = DepreciationRule(2018).fit(X, y)
    assert np.exp(rule.log_retention_) == pytest.approx(0.9)
    np.testing.assert_allclose(rule.predict(X), y)


@pytest.mark.parametrize("name", list(candidates(2018, Settings.fast())))
def test_every_candidate_accepts_an_unseen_category(name, artificial_csv):
    frame = load_training_data(artificial_csv).frame
    model = clone(candidates(2018, Settings.fast())[name])
    model.fit(frame[MODEL_COLUMNS], frame["Selling_Price"].to_numpy())
    unseen = frame[MODEL_COLUMNS].head(2).assign(Fuel_Type="CNG")
    assert np.isfinite(model.predict(unseen)).all()
