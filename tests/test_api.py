import time
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from scipy.sparse import csr_matrix

from recs import api, db, tracking
from recs.serve import serve

MODEL_NAME = "retailrocket-recs"


@pytest.fixture
def registered_models(monkeypatch, tmp_path):
    uri = (tmp_path / "mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    monkeypatch.setenv("MODEL_URI", f"models:/{MODEL_NAME}@champion")
    monkeypatch.setattr(mlflow.tracking._tracking_service.utils, "_tracking_uri", uri)
    monkeypatch.setattr(mlflow.tracking._model_registry.utils, "_registry_uri", uri)
    monkeypatch.setattr(mlflow.tracking.fluent, "_active_experiment_id", None)
    client = mlflow.MlflowClient()

    items = np.array([10, 20, 30])
    kwargs = {
        "knn": SimpleNamespace(items=items, S=csr_matrix([[0., 0.9, 0.4], [0.9, 0., 0.8], [0.4, 0.8, 0.]])),
        "pos": pd.Series(range(len(items)), index=items),
        "cat_test": {99: 1}, "top_leaf": {1: [50]}, "top_par": {2: [60]}, "parent": {1: 2},
        "w_hist": 0.75, "cfg": {"N_SLOTS": 3},
    }
    serve_kwargs = {
        "1": {**kwargs, "pop_list": [10, 20, 30, 40]},
        "2": {**kwargs, "pop_list": [40, 30, 20, 10]},
    }
    for version, inference in serve_kwargs.items():
        bundle = tmp_path / f"bundle-{version}.joblib"
        joblib.dump({"model_version": bundle.stem, "serve_kwargs": inference}, bundle)
        with mlflow.start_run():
            model_uri = tracking._log_model(bundle, MODEL_NAME)
        assert str(mlflow.register_model(model_uri, MODEL_NAME).version) == version
    client.set_registered_model_alias(MODEL_NAME, "champion", "1")
    return client, serve_kwargs


def wait_until_ready(client):
    deadline = time.monotonic() + 10
    while True:
        response = client.get("/ready")
        if response.status_code == 200:
            return response.json()
        assert response.status_code == 503
        assert time.monotonic() < deadline, "API did not load a model"
        time.sleep(0.01)


def metric_value(client, name):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    return next(
        sample.value for family in text_string_to_metric_families(response.text)
        for sample in family.samples if sample.name == name
    )


def test_registry_readiness_retry_parity_and_lineage(registered_models, monkeypatch):
    registry, serve_kwargs = registered_models
    failed_attempt = Event()
    recover = Event()
    alias_calls = []
    model_uris = []
    resolve_alias = mlflow.MlflowClient.get_model_version_by_alias
    load_pyfunc = mlflow.pyfunc.load_model

    def temporarily_unavailable(client, name, alias):
        alias_calls.append((name, alias))
        if len(alias_calls) == 1:
            failed_attempt.set()
            assert recover.wait(timeout=10)
            raise ConnectionError("MLflow temporarily unavailable")
        return resolve_alias(client, name, alias)

    def load_model(model_uri, **kwargs):
        model_uris.append(model_uri)
        return load_pyfunc(model_uri, **kwargs)

    monkeypatch.setattr(mlflow.MlflowClient, "get_model_version_by_alias", temporarily_unavailable)
    monkeypatch.setattr(mlflow.pyfunc, "load_model", load_model)
    monkeypatch.setattr(api, "RETRY_SECONDS", 0.01)
    monkeypatch.setenv("DATABASE_URL", "dbname=api_test")
    connect = MagicMock()
    monkeypatch.setattr(db.psycopg, "connect", connect)
    execute = connect.return_value.__enter__.return_value.execute

    def recommend(client, seed, history, version):
        payload = {"seed": seed} if history is None else {"seed": seed, "history": history}
        response = client.post("/recommend", json=payload)
        expected = serve(seed, history or [], **serve_kwargs[version])
        model_version = f"{MODEL_NAME}/{version}"
        assert response.status_code == 200
        assert response.json() == {"recommendations": expected, "model_version": model_version}
        connect.assert_called_with("dbname=api_test")
        execute.assert_called_with(db.INSERT_SQL, (seed, history or [], expected, model_version))
        return expected

    with TestClient(api.app) as client:
        try:
            assert failed_attempt.wait(timeout=10)
            assert client.get("/health").status_code == 200
            ready = client.get("/ready")
            assert ready.status_code == 503
            assert ready.json() == {"ready": False, "model_version": None}
            before = metric_value(client, "predictions_total")
            assert client.post("/recommend", json={"seed": 10}).status_code == 503
            assert metric_value(client, "predictions_total") == before
            connect.assert_not_called()
        finally:
            recover.set()

        assert wait_until_ready(client) == {"ready": True, "model_version": f"{MODEL_NAME}/1"}
        assert client.get("/health").status_code == 200
        assert alias_calls == [(MODEL_NAME, "champion")] * 2
        assert model_uris == [f"models:/{MODEL_NAME}/1"]

        latency_count = metric_value(client, "prediction_latency_seconds_count")
        input_count = metric_value(client, "prediction_input_count")
        recommend(client, 10, [20], "1")
        recommend(client, 10, None, "1")
        recommend(client, 99, [], "1")
        original_recommendations = recommend(client, -1, [], "1")
        assert metric_value(client, "predictions_total") == before + 4
        assert metric_value(client, "prediction_latency_seconds_count") == latency_count + 4
        assert metric_value(client, "prediction_input_count") == input_count + 4

        registry.set_registered_model_alias(MODEL_NAME, "champion", "2")
        assert client.get("/ready").json()["model_version"] == f"{MODEL_NAME}/1"
        assert recommend(client, -1, [], "1") == original_recommendations
        assert len(alias_calls) == 2
        assert len(model_uris) == 1

    with TestClient(api.app) as restarted:
        assert wait_until_ready(restarted) == {"ready": True, "model_version": f"{MODEL_NAME}/2"}
        assert recommend(restarted, -1, [], "2") != original_recommendations
        assert model_uris == [f"models:/{MODEL_NAME}/1", f"models:/{MODEL_NAME}/2"]
        assert len(alias_calls) == 3


def test_shutdown_interrupts_retry_wait(monkeypatch, caplog):
    def unavailable(*args):
        raise ConnectionError("MLflow temporarily unavailable")

    monkeypatch.setattr(api, "load_registered_model", unavailable)
    with TestClient(api.app) as client:
        deadline = time.monotonic() + 10
        while "retrying in 5 seconds" not in caplog.text:
            assert time.monotonic() < deadline, "API did not enter retry wait"
            time.sleep(0.01)
        assert client.get("/ready").status_code == 503
        shutdown_started = time.monotonic()

    assert time.monotonic() - shutdown_started < api.RETRY_SECONDS
    assert api.app.state.loaded_model is None
