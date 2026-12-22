import math
import time
from contextlib import asynccontextmanager
from typing import Annotated, Any

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.features.core import RAW_COLUMNS, build_feature_matrix
from src.serving import metrics
from src.serving.config import Settings
from src.serving.database import PredictionLog, get_db, init_db
from src.serving.model_loader import LoadedModel, load_serving_model
from src.serving.refresh import ModelRefresher
from src.serving.schemas import HealthResponse, PredictionResponse, TransactionRequest

DbSession = Annotated[Session, Depends(get_db)]
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    init_db()
    # Model, threshold and version live in one immutable object: replacing it is atomic.
    app.state.serving = load_serving_model(settings)
    app.state.default_version = settings.model_version
    metrics.set_model(app.state.serving.model_version if app.state.serving else None)
    refresher = None
    if settings.model_refresh_seconds > 0 and settings.model_source == "mlflow":
        refresher = ModelRefresher(settings, app.state)
        refresher.start()
    yield
    if refresher is not None:
        refresher.stop()
    app.state.serving = None
    metrics.mark_process_stopped()


def _serving(request: Request) -> LoadedModel | None:
    """The model being served. Read it once per request: it can be swapped any time."""
    return getattr(request.app.state, "serving", None)

app = FastAPI(lifespan=lifespan)
metrics.instrument(app)

def _json_safe(value: Any) -> Any:
    """Replace NaN and infinity, which JSON cannot carry, with their names."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    """The usual 422 body; without this, a NaN field would end in a 500."""
    return JSONResponse(
        status_code=422, content={"detail": _json_safe(jsonable_encoder(exc.errors()))}
    )


@app.get("/health", response_model=HealthResponse)
def health(request: Request, db: DbSession) -> HealthResponse:
    serving = _serving(request)
    model_loaded = serving is not None
    model_version = (
        serving.model_version
        if serving
        else getattr(request.app.state, "default_version", "unknown")
    )
    try:
        db.execute(text("SELECT 1"))
        db_connected = True
    except SQLAlchemyError:
        db_connected = False
    
    overall_status = "ok" if (model_loaded and db_connected) else "degraded"
    return HealthResponse(
        status=overall_status,
        model_loaded=model_loaded,
        db_connected=db_connected,
        model_version=model_version,
    )

@app.get("/live")
async def live() -> dict[str, str]:
    """Liveness probe: the process answers. It does not touch the database."""
    return {"status": "alive"}


@app.get("/ready")
async def ready(request: Request) -> dict[str, str]:
    """Readiness probe: 503 until a model is loaded. It does not touch the database."""
    if _serving(request) is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not loaded"
        )
    return {"status": "ready"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TransactionRequest, request: Request, db: DbSession) -> PredictionResponse:
    serving = _serving(request)
    if serving is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not loaded")

    start = time.perf_counter()
    raw_dict = payload.model_dump()
    # TransactionRequest has already checked the fields: present, finite, Time/Amount >= 0.
    raw_row = np.array([[raw_dict[column] for column in RAW_COLUMNS]])
    threshold = serving.threshold
    model_version = serving.model_version
    prob = float(serving.model.predict_proba(build_feature_matrix(raw_row))[0, 1])
    is_fraud = prob >= threshold
    latency_ms = ((time.perf_counter()) - start) * 1000.0
    
    log_entry = PredictionLog(
        input_features=raw_dict,
        fraud_probability=prob,
        is_fraud=is_fraud,
        threshold=threshold,
        model_version=model_version,
        latency_ms=latency_ms,
    )
    db.add(log_entry)
    db.commit()
    metrics.record_prediction(prob, is_fraud)

    return PredictionResponse(
        is_fraud=is_fraud,
        fraud_probability=prob,
        threshold=threshold,
        model_version=model_version,
        latency_ms=latency_ms,
    )
    
    