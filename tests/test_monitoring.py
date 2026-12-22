from car_price import monitoring
from car_price.config import RAW_CSV
from car_price.data import load_training_data


def _frame():
    return load_training_data(RAW_CSV).frame


def test_same_distribution_is_stable():
    frame = _frame()
    report = monitoring.drift_report(frame, monitoring.drift_reference(frame))
    assert report["status"] == "stable"


def test_shifted_input_raises_an_alert():
    frame = _frame()
    reference = monitoring.drift_reference(frame)
    report = monitoring.drift_report(frame.assign(Driven_kms=300_000), reference)
    assert report["status"] == "alert"
    assert report["features"]["Driven_kms"]["status"] == "alert"
    assert report["features"]["Year"]["status"] == "stable"


def test_small_sample_gives_no_verdict():
    frame = _frame()
    report = monitoring.drift_report(frame.head(5), monitoring.drift_reference(frame))
    assert report["status"] == "insufficient_data"
