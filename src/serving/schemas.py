from pydantic import BaseModel, ConfigDict, Field, create_model

v_fields = {f"V{i}": (float, ...) for i in range(1, 29)}

TransactionRequest = create_model(
    "TransactionRequest",
    __config__=ConfigDict(allow_inf_nan=False, extra="forbid"),
    Time=(float, Field(ge=0)),
    **v_fields,
    Amount=(float, Field(ge=0)),
)


class PredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    model_version: str
    latency_ms: float = Field(ge=0.0)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    db_connected: bool
    model_version: str
