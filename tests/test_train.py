import json

import numpy as np
import pandas as pd

from car_price import train
from car_price.config import Settings
from car_price.predict import Predictor

from .conftest import make_artificial_vehicles


def test_training_is_reproducible(artificial_csv, trained, tmp_path):
    out, _ = trained
    train.run(artificial_csv, tmp_path / "models", tmp_path / "reports", Settings.fast())
    first = (out / "reports" / "metrics.json").read_bytes()
    assert first == (tmp_path / "reports" / "metrics.json").read_bytes()


def test_no_row_is_in_both_train_and_test(trained):
    out, outcome = trained
    meta = json.loads((out / "models" / "metadata.json").read_text())
    data = outcome["metrics"]["data"]
    assert len(set(meta["training_row_hashes"])) == data["rows_train"]
    assert data["rows_train"] + data["rows_test"] == data["rows_used"]


def test_selection_prefers_the_simple_model():
    cv = {
        "simple": {"mae_mean": 1.0, "mae_std": 0.2},
        "slightly_better": {"mae_mean": 0.9, "mae_std": 0.1},
    }
    assert train.select_model(cv) == "simple"
    cv["clearly_better"] = {"mae_mean": 0.7, "mae_std": 0.1}
    assert train.select_model(cv) == "clearly_better"


def test_worse_model_is_not_promoted(artificial_csv, tmp_path):
    models = tmp_path / "models"
    cfg = Settings.fast()
    train.run(artificial_csv, models, tmp_path / "r", cfg)
    before = (models / "metadata.json").read_bytes()
    fresh = tmp_path / "fresh.csv"
    make_artificial_vehicles(seed=9).to_csv(fresh, index=False)
    outcome = train.run(fresh, models, tmp_path / "r", cfg, forced_model="dummy_median")
    assert outcome["decision"]["promote"] is False
    assert (models / "metadata.json").read_bytes() == before
    assert (models / "candidate" / "model.joblib").is_file()


def test_comparison_excludes_rows_seen_by_the_current_model(trained, artificial_csv):
    out, _ = trained
    predictor = Predictor.load(out / "models")
    frame = train.load_training_data(artificial_csv).frame
    seen = set(predictor.metadata["training_row_hashes"])
    train_only = frame[[h in seen for h in train.row_hashes(frame)]]
    decision = train.compare_with_current(
        predictor.model, train_only, out / "models", Settings.fast()
    )
    assert decision["promote"] is False
    assert "only 0 rows" in decision["reason"]


def test_conformal_quantile_covers_training_scores(trained, artificial_csv):
    out, _ = trained
    frame = train.load_training_data(artificial_csv).frame
    scored = Predictor.load(out / "models").predict_clean(frame)
    inside = (frame["Selling_Price"] >= scored["lower"]) & (
        frame["Selling_Price"] <= scored["upper"]
    )
    assert 0.65 <= np.mean(inside) <= 1


def test_command_line_reports_bad_data(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(path, index=False)
    code = train.main(["--data", str(path), "--models", str(tmp_path / "m")])
    assert code == 2
