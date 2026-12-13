"""Serve the registered Retailrocket model and log prediction lineage."""
import asyncio
import logging
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from mlflow.pyfunc import PyFuncModel
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from recs.db import save_prediction
from recs.metrics import INPUTS, LATENCY, PREDICTIONS

logger = logging.getLogger(__name__)

DEFAULT_MODEL_URI = "models:/retailrocket-recs@champion"
RETRY_SECONDS = 5


@dataclass(frozen=True)
class LoadedModel:
    model: PyFuncModel
    version: str


class RecommendationRequest(BaseModel):
    seed: int
    history: list[int] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    model_version: str
    recommendations: list[int]


def load_registered_model(tracking_uri: str, model_uri: str) -> LoadedModel:
    match = re.fullmatch(r"models:/([^/@]+)(?:@([^/@]+)|/([1-9][0-9]*))", model_uri)
    if not match:
        raise ValueError("MODEL_URI must identify a registered model alias or version")
    if not tracking_uri or tracking_uri.lower() == "none":
        raise ValueError("Set MLFLOW_TRACKING_URI to serve a registered model")

    name, alias, version = match.groups()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    if alias is not None:
        version = mlflow.MlflowClient().get_model_version_by_alias(name, alias).version

    # The packaged model loads its bundle into memory in load_context.
    # Give each attempt its own directory so partial downloads are cleaned up.
    with TemporaryDirectory(prefix="recs-model-") as directory:
        model = mlflow.pyfunc.load_model(f"models:/{name}/{version}", dst_path=directory)
    return LoadedModel(model, f"{name}/{version}")


async def load_until_ready(app: FastAPI, stop: asyncio.Event) -> None:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    model_uri = os.environ.get("MODEL_URI", DEFAULT_MODEL_URI)
    while not stop.is_set():
        try:
            loaded = await asyncio.to_thread(load_registered_model, tracking_uri, model_uri)
        except Exception as exc:
            if not stop.is_set():
                logger.warning("Model load failed, retrying in %s seconds: %s", RETRY_SECONDS, exc)
                try:
                    await asyncio.wait_for(stop.wait(), timeout=RETRY_SECONDS)
                except TimeoutError:
                    continue
        else:
            if not stop.is_set():
                app.state.loaded_model = loaded
                logger.info("Serving %s from %s", loaded.version, model_uri)
            return


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.loaded_model = None
    stop = asyncio.Event()
    worker = asyncio.create_task(load_until_ready(app, stop))
    try:
        yield
    finally:
        stop.set()
        await worker
        app.state.loaded_model = None


app = FastAPI(title="Retailrocket Recommendation API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready", responses={503: {"description": "No model loaded"}})
def ready(request: Request, response: Response):
    loaded = request.app.state.loaded_model
    if loaded is None:
        response.status_code = 503
        return {"ready": False, "model_version": None}
    return {"ready": True, "model_version": loaded.version}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/recommend", response_model=RecommendationResponse, responses={503: {"description": "No model loaded"}})
def recommend(payload: RecommendationRequest, request: Request):
    loaded = request.app.state.loaded_model
    if loaded is None:
        raise HTTPException(status_code=503, detail="No model loaded")

    with LATENCY.time():
        inputs = pd.DataFrame({"seed": [payload.seed], "history": [payload.history]})
        result = loaded.model.predict(inputs)
        recommendations = [int(item) for item in result["recommendations"].iloc[0]]
        save_prediction(payload.seed, payload.history, recommendations, loaded.version)

    PREDICTIONS.inc()
    INPUTS.observe(len(payload.history))
    logger.info(
        "Recommended items seed=%s history_len=%s recommendations=%s model_version=%s",
        payload.seed,
        len(payload.history),
        len(recommendations),
        loaded.version,
    )
    return RecommendationResponse(model_version=loaded.version, recommendations=recommendations)
