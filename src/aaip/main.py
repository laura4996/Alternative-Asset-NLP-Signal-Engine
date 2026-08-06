"""FastAPI application entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config.logging import configure_logging
from .config.settings import settings
from .container import Container
from .database import init_db
from .interfaces.api import router as api_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    load_dotenv()
    configure_logging()
    try:
        await init_db()
    except Exception as exc:
        logger.warning("Database initialization skipped: %s", exc)
    container = Container()
    container.init_resources()
    app.state.container = container
    yield
    await container.shutdown_resources()


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api/v1")


@app.get("/health", tags=["system"])
async def health():
    """Health-check endpoint."""
    return {"status": "ok", "app": settings.app_name}


@app.get("/", tags=["system"])
async def root():
    return {
        "app": settings.app_name,
        "version": "0.1.0",
        "docs": "/docs",
    }
