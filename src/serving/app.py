import time
from contextlib import asynccontextmanager
from typing import Annotated

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.data_validation.schema import validate_inference_data
from src.features.engineer import build_features
from src.serving.config import Settings
from src.serving.database import PredictionLog, get_db, init_db
from src.serving.schemas import HealthResponse, PredictionResponse, TransactionRequest

DbSession = Annotated[Session, Depends(get_db)]
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    init_db()
    if settings.model_path.exists():
        artifact = joblib.load(settings.model_path)
        app.state.model = artifact["model"]
        app.state.threshold = float(artifact["threshold"])
        app.state.model_version = settings.model_version
    else:
        app.state.model = None
        app.state.threshold = 0.5
        app.state.model_version = settings.model_version
    yield
    app.state.model = None

app = FastAPI(lifespan=lifespan)

@app.get("/health", response_model=HealthResponse)
def health(request: Request, db: DbSession) -> HealthResponse:
    model_loaded = getattr(request.app.state, "model", None) is not None
    model_version = getattr(request.app.state, "model_version", "unknown")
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

@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TransactionRequest, request: Request, db: DbSession) -> PredictionResponse:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not loaded")
    
    model_version = getattr(request.app.state, "model_version", "unknown")
    start = time.perf_counter()
    raw_dict = payload.model_dump()
    raw_df = pd.DataFrame([raw_dict])
    threshold = float(getattr(request.app.state, "threshold", 0.5))
    feature_df = build_features(validate_inference_data(raw_df))
    prob = float(model.predict_proba(feature_df)[0,1])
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

    return PredictionResponse(
        is_fraud=is_fraud,
        fraud_probability=prob,
        threshold=threshold,
        model_version=model_version,
        latency_ms=latency_ms,
    )
    
    