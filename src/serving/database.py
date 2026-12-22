from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Engine,
    Float,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from src.serving.config import Settings


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )
    input_features: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    fraud_probability: Mapped[float] = mapped_column(Float, nullable=False)
    is_fraud: Mapped[bool] = mapped_column(Boolean, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)


def build_engine(database_url: str, pool_size: int = 10) -> Engine:
    """Create SQAlchemy with SQLite thread-safety and pool health checks."""
    if database_url.startswith("sqlite"):
        options: dict[str, Any] = {"connect_args": {"check_same_thread": False}}
    else:
        options = {"pool_size": pool_size, "max_overflow": 0}
    return create_engine(
        database_url,
        **options,
        pool_pre_ping=True,  # Auto detect and reconnect if Postgres container restart
    )


settings = Settings()
engine = build_engine(settings.database_url, settings.db_pool_size)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db(target_engine: Engine | None = None) -> None:
    """Create database tables if they do not exist yet.

    Several workers or pods can start at once on an empty database. Only one CREATE TABLE
    wins; the others fail, and their second pass finds the table.
    """
    bind = target_engine or engine
    try:
        Base.metadata.create_all(bind=bind)
    except (IntegrityError, ProgrammingError):
        Base.metadata.create_all(bind=bind)


def get_db() -> Iterator[Session]:
    """Yield a database session per request and guarantee clean via finally"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
