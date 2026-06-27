"""Shared FastAPI dependencies."""
from sqlalchemy.engine import Engine

_engine: Engine | None = None


def set_engine(engine: Engine) -> None:
    global _engine
    _engine = engine


def get_db_engine() -> Engine:
    return _engine
