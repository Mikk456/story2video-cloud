from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import health_check, job_manager, router
from app.config import settings
from app.models.schemas import HealthCheckResponse


@asynccontextmanager
async def lifespan(_app: FastAPI):
    job_manager.reconcile_disconnected_workers()
    yield


app = FastAPI(
    title="Story2Video AI — Remote Cloud Orchestrator",
    version=settings.orchestrator_version,
    description=(
        "Strict ₹0 CPU cloud orchestrator for Story2Video AI. "
        "Separates lightweight HTTPS API & SQLite job checkpointing from ephemeral free-compute GPU workers "
        "(Whisper.cpp -> Qwen2.5-1.5B-Instruct -> Wan2.1 T2V-1.3B -> FFmpeg)."
    ),
    lifespan=lifespan,
)

cors_origins = settings.parsed_cors_origins()
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Authorization", "Content-Type"],
    )

app.include_router(router)


@app.get("/", response_model=HealthCheckResponse, tags=["health"])
def root_probe() -> HealthCheckResponse:
    return health_check()


@app.get("/health", response_model=HealthCheckResponse, tags=["health"])
def root_health() -> HealthCheckResponse:
    return health_check()
