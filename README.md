# Used Vehicle Price Prediction

Estimates the selling price of a used car or two-wheeler, with an 80% price range and the factors
behind the estimate. Built for the **CodeAlpha Data Science internship, Task 3**.

> **Educational model.** About 300 Indian listings, no later than 2018. The software is built to
> production standards; the *model* is not fit for real pricing decisions. See [Limits](#limits).

**Live demo**: https://codealphacarpriceprediction-aifu9yzevwxk9tyt8lnvdq.streamlit.app/

![Application](docs/app.png)

## Problem

*At what price should I list or negotiate this vehicle?* Too high and it does not sell, too low and
money is lost. The main metric is therefore the mean absolute error (MAE), in lakh INR
(1 lakh = 100,000 INR; the source does not state the unit, this is an assumption).

## Results

All figures come from [`reports/metrics.json`](reports/metrics.json), written by the training run.

**Final test, 60 vehicles never used before:**

| Model | MAE | RMSE | R² | Median relative error |
|---|---|---|---|---|
| `depreciation_rule` | 0.573 | 0.901 | 0.976 | 10.8% |
| `dummy_median` | 3.564 | 6.068 | -0.083 | 58.1% |

- 95% bootstrap interval of the MAE: 0.407 to 0.762.
- The 80% price range contained 86.7% of the real prices.
- MAE by type: cars 0.826 (40 rows), two-wheelers 0.068 (20 rows).

**Cross-validation on the 239 training rows** (5 folds x 5 repeats, mean ± standard deviation of the MAE):

| Model | Random folds | Folds grouped by vehicle model |
|---|---|---|
| `dummy_median` | 3.257 ± 0.510 | 3.330 ± 0.738 |
| `depreciation_rule` | 0.593 ± 0.110 | 0.599 ± 0.210 |
| `linear` | 1.104 ± 0.192 | 1.154 ± 0.366 |
| `ridge` | 1.104 ± 0.205 | 1.141 ± 0.345 |
| `log_ridge` | 0.543 ± 0.094 | 0.572 ± 0.176 |
| `log_ridge_by_segment` | 0.581 ± 0.112 | 0.590 ± 0.155 |
| `random_forest` | 0.706 ± 0.253 | 0.907 ± 0.352 |
| `log_random_forest` | 0.676 ± 0.237 | 0.926 ± 0.400 |
| `log_gradient_boosting` | 0.630 ± 0.180 | 0.818 ± 0.328 |

### The simplest model wins

The model kept is a depreciation rule with **one learned parameter**:

```text
price = price when new x (1 - 0.1095) ^ age
```

`log_ridge` has a lower mean error and wins 80% of the folds, but the gap (0.049) is smaller than one
standard deviation (0.110). The rule "a more complex model must win by more than one standard
deviation" was set before seeing any score, so it is applied. Consequence: **distance, fuel, seller,
gearbox and owners are validated and can trigger warnings, but do not change the estimate.**
To propose the richer model instead: `python -m car_price.train --model log_ridge`. As for any
retraining, it replaces the current model only if it is at least as good on the shared test rows.

| Success criterion set before modelling | Result |
|---|---|
| Test MAE at least 50% below the median predictor | Met: 83.9% lower |
| Test MAE below a simple depreciation rule | **Not met**: the rule itself is the model kept |
| Coverage of the 80% range between 70% and 90% | Met: 86.7% |

![Test predictions](reports/figures/test_predictions.png)

## Quick start

Python 3.12 or later is needed. The pinned versions were tested with 3.13.

| Task | Linux / macOS | Windows PowerShell |
|---|---|---|
| Set up | `make setup` | `py -3.13 -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements-dev.txt; $env:PYTHONPATH="src"` |
| Train | `make train` | `python -m car_price.train` |
| Test | `make test` | `python -m pytest` |
| Lint | `make lint` | `ruff check .; ruff format --check .` |
| API | `make api` | `uvicorn car_price.api:app --port 8000` |
| Application | `make app` | `streamlit run app/streamlit_app.py` |
| Docker | `make docker` | `docker compose up --build --detach --wait` |
| Notebook | `make notebook` | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_analysis.ipynb` |
| Drift report | `make drift` | `python -m car_price.monitoring` |

In a new PowerShell window, activate the environment and set `$env:PYTHONPATH="src"` again.

## Architecture

```mermaid
flowchart LR
    CSV[data/raw CSV] --> V[data.py<br/>schema validation]
    V --> T[train.py<br/>compare, select, calibrate]
    F[features.py<br/>pipelines] --> T
    T --> M[(models/<br/>model + metadata)]
    T --> R[reports/<br/>metrics + figures]
    M --> P[predict.py<br/>single entry point]
    P --> API[FastAPI]
    P --> APP[Streamlit]
    API --> L[(prediction log)]
    APP --> L
    L --> D[monitoring.py<br/>drift report]
```

## Method

1. **Validation**: types, bounds and categories. 301 rows, no invalid one, 2 exact duplicates removed
   (a copy in both training and test would leak the answer).
2. **Frozen reference year**: age is `2018 - Year`, from the data, saved with the model. Using today's date
   would silently shift every estimate each year.
3. **Cars and two-wheelers**: the file mixes 198 cars and 101 two-wheelers. One model per type was tested
   (`log_ridge_by_segment`) and did not help, so there is one model, with a price range calibrated per type.
4. **Split**: 80/20, seed 42. Every learned step lives in a scikit-learn pipeline, refitted inside each fold.
5. **Vehicle name**: most names are rare, so no one-hot encoding. An out-of-fold target encoding
   changes the MAE of `log_ridge` from 0.543 to 0.540 on random folds, and from 0.572 to 0.596 on unknown models.
6. **Extreme distances**: one scooter shows 500,000 km. No row is deleted for that; without the 2 vehicles
   above 200,000 km, the MAE is 0.595 instead of 0.593.
7. **Price range**: cross-conformal, calibrated on training rows only. No selling price exceeds the new price.

The full reasoning is in [`notebooks/01_analysis.ipynb`](notebooks/01_analysis.ipynb), and in French in [`docs/GUIDE_FR.md`](docs/GUIDE_FR.md).

## API

| Route | Role |
|---|---|
| `GET /health` | state and model version |
| `GET /model-info` | metrics, date, validity domain |
| `POST /predict` | estimate, 80% range, unit, version, warnings |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "car_name": "swift", "year": 2014, "present_price": 6.87, "driven_kms": 42450,
  "fuel_type": "Diesel", "selling_type": "Dealer", "transmission": "Manual", "owner": 0
}'
```

Response:

```json
{
  "estimate": 4.319,
  "lower": 3.475,
  "upper": 5.369,
  "estimate_inr": 431937,
  "unit": "lakh INR",
  "vehicle_type": "car",
  "model_version": "20261222-dd5f088b",
  "warnings": []
}
```

An invalid input returns 422 with a message. A valid but unusual input returns an estimate with a
warning. For a model name not in the catalogue, add `"vehicle_type": "car"` or `"two_wheeler"`.
Set `API_KEY` to require the `X-API-Key` header. Interactive documentation: `/docs`.

## Retrain on your data

```bash
python -m car_price.train --data my_sales.csv
```

Same columns; `Kms_Driven` and `Seller_Type` are accepted, as is an optional `Vehicle_Type`. The new
model replaces the current one only if its MAE is at least as good on rows that neither model saw
in training (at least 30). Otherwise it is stored in `models/candidate/`. After a promotion, update
the figures in the documents: `tests/test_docs.py` fails until they match `metrics.json`.

## Monitoring

Predictions are logged to `logs/predictions.jsonl` without the vehicle name (free text). Disable with
`PREDICTION_LOG_ENABLED=false`. `python -m car_price.monitoring` compares recent inputs with the
training data using the Population Stability Index: below 0.10 stable, 0.10 to 0.25 watch, 0.25 or
more alert (exit code 1). It needs at least 100 predictions.

## Deployment

**Streamlit Community Cloud**: push the repository to GitHub, then on https://share.streamlit.io create
an app with main file `app/streamlit_app.py` and Python 3.13. The application does not need the API.
**Docker**: `docker compose up --build --detach --wait` starts the API on port 8000 and the
application on 8501, as a non-root user.

## Limits

- 299 usable rows, one country, prices no later than 2018.
- The brief mentions *brand goodwill* and *horsepower*. **These columns are not in the file**, and
  they are not invented here. Condition and location are missing too.
- One depreciation rate for all: some models lose value faster. Three of the four largest test errors
  are *Corolla Altis*, all overestimated.
- Coverage is an average. It is not guaranteed for each vehicle.

**Before any real use**: recent local data with the same columns, enough volume (at least several
thousand sales), retraining, validation on the target market, then a pilot phase with human review.

## Data

[Car price prediction (used cars)](https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars),
by vijayaadithyan V.G on Kaggle, licence **CC0: Public Domain**, so the CSV is included.
SHA-256: `7f4f8dd90147fd735e4e5a02d174995b7d2d404837b6f11769f364b7c5f48024`.

## Licence

Code under the [MIT licence](LICENSE). Project made during the [CodeAlpha](https://www.codealpha.tech) Data Science internship.
