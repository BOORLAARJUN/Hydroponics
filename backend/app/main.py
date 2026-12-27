"""FastAPI application entrypoint with lifespan DB initialization."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router
from backend.app.auth import ensure_default_users
from backend.app.database import Base, SessionLocal, engine
from backend.app.services.ml_service import sync_datasets_and_clients_to_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        ensure_default_users(db)
        sync_datasets_and_clients_to_db(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title="Federated AI Hydroponic Monitoring and Forecasting API",
    version="1.0.0",
    description=(
        "Offline federated GRU simulations for hydroponic nutrient and IoT4Lettuce "
        "environmental forecasting. Climate forecasts are separate from nutrient optimization."
    ),
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
