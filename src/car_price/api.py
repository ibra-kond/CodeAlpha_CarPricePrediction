"""REST API. All the logic lives in predict.py."""

from __future__ import annotations

import hmac
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .data import NUMERIC_RULES, SchemaError
from .monitoring import log_prediction
from .predict import ModelUnavailableError, Predictor

logger = logging.getLogger(__name__)


def _number(column: str, description: str):
    rule = NUMERIC_RULES[column]
    low = {"gt": rule.low} if rule.exclusive_low else {"ge": rule.low}
    return Field(le=rule.high, description=description, **low)


class VehicleIn(BaseModel):
    """Vehicle to estimate."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "car_name": "swift",
                "year": 2014,
                "present_price": 6.87,
                "driven_kms": 42450,
                "fuel_type": "Diesel",
                "selling_type": "Dealer",
                "transmission": "Manual",
                "owner": 0,
            }
        },
    )

    car_name: str = Field(min_length=1, max_length=80)
    year: int = _number("Year", "Year of the vehicle")
    present_price: float = _number("Present_Price", "Price when new, lakh INR")
    driven_kms: float = _number("Driven_kms", "Distance driven, km")
    fuel_type: Literal["Petrol", "Diesel", "CNG"]
    selling_type: Literal["Dealer", "Individual"]
    transmission: Literal["Manual", "Automatic"]
    owner: int = _number("Owner", "Number of previous owners")
    vehicle_type: Literal["car", "two_wheeler"] | None = Field(
        default=None, description="Needed only when it cannot be deduced from car_name"
    )

    def to_record(self) -> dict:
        return {
            "Car_Name": self.car_name,
            "Year": self.year,
            "Present_Price": self.present_price,
            "Driven_kms": self.driven_kms,
            "Fuel_Type": self.fuel_type,
            "Selling_type": self.selling_type,
            "Transmission": self.transmission,
            "Owner": self.owner,
            "Vehicle_Type": self.vehicle_type,
        }


class PredictionOut(BaseModel):
    """Estimate, 80 % interval and warnings."""

    estimate: float
    lower: float
    upper: float
    estimate_inr: int
    unit: str
    vehicle_type: str
    model_version: str
    warnings: list[str]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        app.state.predictor = Predictor.load()
    except ModelUnavailableError as exc:
        logger.error("%s", exc)
        app.state.predictor = None
    yield


app = FastAPI(
    title="Used vehicle price API",
    version=__version__,
    description="Educational model, not for real pricing decisions.",
    lifespan=lifespan,
)

_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def check_api_key(key: Annotated[str | None, Security(_key_header)]) -> None:
    """Active only when the API_KEY environment variable is set."""
    expected = os.environ.get("API_KEY", "")
    if expected and not hmac.compare_digest((key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")


def get_predictor(request: Request) -> Predictor:
    if request.app.state.predictor is None:
        raise HTTPException(status_code=503, detail="Model unavailable. Run `make train`.")
    return request.app.state.predictor


Model = Annotated[Predictor, Depends(get_predictor)]


@app.get("/health")
def health(model: Model) -> dict[str, str]:
    """Service state and model version; 503 when no model is loaded."""
    return {"status": "ok", "model_version": model.version}


@app.get("/model-info", dependencies=[Depends(check_api_key)])
def model_info(model: Model) -> dict:
    """Metrics, training date and validity domain."""
    return model.info()


@app.post("/predict", dependencies=[Depends(check_api_key)])
def predict(vehicle: VehicleIn, model: Model) -> PredictionOut:
    """Estimate the selling price of one vehicle."""
    record = vehicle.to_record()
    try:
        result = model.predict_one(record)
    except SchemaError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    log_prediction(record, result)
    return PredictionOut(**result.to_dict())
