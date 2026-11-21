"""Retailrocket inference-only API with Session 4 monitoring and DB logging."""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from recs.db import save_prediction
from recs.metrics import INPUTS, LATENCY, PREDICTIONS
from recs.serve import serve

logger = logging.getLogger(__name__)


class RecommendationRequest(BaseModel):
    seed: int
    history: list[int] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    model_version: str
    recommendations: list[int]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.environ.get("MODEL_PATH", "/app/models/current.joblib"))
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    bundle = joblib.load(model_path)
    app.state.model_version = str(bundle["model_version"])
    app.state.serve_kwargs = bundle["serve_kwargs"]
    logger.info("Loaded model version=%s path=%s", app.state.model_version, model_path)
    yield


app = FastAPI(title="Retailrocket Recommendation API", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.model_version}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/recommend", response_model=RecommendationResponse)
def recommend(payload: RecommendationRequest, request: Request):
    model_version = request.app.state.model_version

    with LATENCY.time():
        result = serve(
            payload.seed,
            payload.history,
            **request.app.state.serve_kwargs,
        )
        recommendations = [int(item) for item in result]
        save_prediction(payload.seed, payload.history, recommendations, model_version)

    PREDICTIONS.inc()
    INPUTS.observe(len(payload.history))
    logger.info(
        "Recommended items seed=%s history_len=%s recommendations=%s model_version=%s",
        payload.seed,
        len(payload.history),
        len(recommendations),
        model_version,
    )
    return RecommendationResponse(model_version=model_version, recommendations=recommendations)
