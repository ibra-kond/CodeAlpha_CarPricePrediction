"""Published figures must be those of reports/metrics.json."""

import json

import pytest

from car_price.config import REPORTS_DIR, ROOT

METRICS = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))
NAME = METRICS["selected_model"]
TEST = METRICS["test"]
MAE = f"{TEST['models'][NAME]['mae']:.3f}"


@pytest.mark.parametrize(
    "document",
    ["README.md", "docs/MODEL_CARD.md", "docs/GUIDE_FR.md", "docs/LINKEDIN.md"],
)
def test_test_error_is_quoted_exactly(document):
    text = (ROOT / document).read_text(encoding="utf-8").replace(",", ".")
    assert MAE in text


def test_readme_tables_match_metrics():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for model, scores in METRICS["cv_random"].items():
        grouped = METRICS["cv_grouped_by_name"][model]
        row = (
            f"| `{model}` | {scores['mae_mean']:.3f} ± {scores['mae_std']:.3f} "
            f"| {grouped['mae_mean']:.3f} ± {grouped['mae_std']:.3f} |"
        )
        assert row in text, row
    for model, scores in TEST["models"].items():
        row = f"| `{model}` | {scores['mae']:.3f} | {scores['rmse']:.3f} | {scores['r2']:.3f} |"
        assert row in text, row
    low, high = TEST["ci95"]["mae"]
    assert f"{low:.3f} to {high:.3f}" in text
    assert f"{TEST['coverage']:.1%}" in text
