"""Sprint 5 — FastAPI application entry point."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from sqlalchemy import create_engine

from icds.api import deps
from icds.api.routes import router
from icds.ingestion.db import Base

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    Path("data").mkdir(exist_ok=True)
    engine = create_engine("sqlite:///data/icds.db")
    Base.metadata.create_all(engine)
    deps.set_engine(engine)
    logger.info("Database ready.")
    yield
    engine.dispose()


app = FastAPI(title="ICDS — Intelligent Candidate Discovery System", lifespan=lifespan)
app.include_router(router)

# Re-export so tests can reference the same object for dependency_overrides
get_db_engine = deps.get_db_engine
