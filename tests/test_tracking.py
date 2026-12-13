import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
import yaml

from recs import tracking, train
from recs.config import load_config
from recs.data import frame_sha256
from recs.serve import serve
from recs.window import holdout_fingerprint, make_window

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def test_tracking_configuration(monkeypatch, tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["mlflow"] = {"tracking_uri": "https://configured.example", "experiment": "experiments", "model_name": "model"}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    cfg = load_config(config)
    assert cfg["MLFLOW_TRACKING_URI"] == "https://configured.example"
    assert cfg["MLFLOW_EXPERIMENT"] == "experiments"
    assert cfg["MLFLOW_MODEL_NAME"] == "model"

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://override.example")
    assert load_config(config)["MLFLOW_TRACKING_URI"] == "https://override.example"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "none")
    assert load_config(config)["MLFLOW_TRACKING_URI"] == "none"

    del raw["mlflow"]
    config.write_text(yaml.safe_dump(raw))
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    assert load_config(config)["MLFLOW_TRACKING_URI"] == "none"


def test_git_lineage_includes_untracked_source(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    git("init", "-q")
    source = tmp_path / "model.py"
    source.write_text("value = 1\n")
    (tmp_path / ".gitignore").write_text("*.joblib\n.env\n")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false", "commit", "-qm", "Initial")
    commit = git("rev-parse", "HEAD")
    (tmp_path / "model.joblib").touch()
    (tmp_path / ".env").touch()
    assert tracking.git_lineage(tmp_path) == {"git_commit": commit, "git_dirty": "false"}

    extra_source = tmp_path / "extra.py"
    extra_source.touch()
    assert tracking.git_lineage(tmp_path) == {"git_commit": commit, "git_dirty": "true"}
    extra_source.unlink()
    source.write_text("value = 2\n")
    assert tracking.git_lineage(tmp_path) == {"git_commit": commit, "git_dirty": "true"}


def test_frame_fingerprint_matches_existing_csv_and_tracks_row_changes():
    frame = pd.DataFrame({"ts": pd.to_datetime(["2015-09-04 01:00", "2015-09-04 02:00"]), "itemid": [10, 20]})
    expected = hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    assert frame_sha256(frame) == expected
    assert frame_sha256(frame.iloc[::-1]) != expected
    assert frame_sha256(frame.assign(itemid=[10, 21])) != expected


def test_disabled_training_uses_existing_entry_point(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", " NoNe ")
    monkeypatch.setattr(train, "load_config", lambda **kwargs: load_config(CONFIG_PATH, **kwargs))

    def unexpected(*args, **kwargs):
        pytest.fail("Disabled tracking contacted MLflow")

    monkeypatch.setattr(mlflow, "set_tracking_uri", unexpected)
    monkeypatch.setattr(mlflow, "start_run", unexpected)
    monkeypatch.setattr(train, "log_training_result", unexpected)
    calls = []

    def run(cfg):
        calls.append(cfg)
        return tmp_path / "model.joblib"

    monkeypatch.setattr(train, "_run_training", run)
    train.main([])
    assert len(calls) == 1


def test_enabled_tracking_propagates_server_failure(monkeypatch):
    cfg = load_config(CONFIG_PATH)
    cfg["MLFLOW_TRACKING_URI"] = "https://unavailable.example"

    def unavailable(*args, **kwargs):
        raise ConnectionError("tracking server unavailable")

    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(mlflow, "set_experiment", unavailable)
    with pytest.raises(ConnectionError, match="tracking server unavailable"):
        with tracking.training_run(cfg):
            pytest.fail("Training should not start with an unavailable tracking server")


@pytest.fixture
def local_tracking(monkeypatch, tmp_path):
    uri = (tmp_path / "mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    # Keep the real local store isolated from the caller's global tracking configuration.
    monkeypatch.setattr(mlflow.tracking._tracking_service.utils, "_tracking_uri", uri)
    monkeypatch.setattr(mlflow.tracking.fluent, "_active_experiment_id", None)
    cfg = load_config(CONFIG_PATH)
    return cfg, mlflow.MlflowClient(tracking_uri=uri)


def test_training_exception_marks_run_failed(local_tracking):
    cfg, client = local_tracking
    with pytest.raises(RuntimeError, match="training error"):
        with tracking.training_run(cfg) as run:
            raise RuntimeError("training error")
    assert client.get_run(run.info.run_id).info.status == "FAILED"


def test_investigation_run_records_scored_cohort_in_separate_experiment(local_tracking):
    cfg, client = local_tracking
    historical = pd.DataFrame({
        "visitor": [1, 2], "itemid": [10, 20], "ts": [cfg["VALID_START"]] * 2, "ev": [0, 0],
    })
    events = pd.DataFrame({
        "visitor": [1, 1, 2, 2], "itemid": [11, 12, 21, 22],
        "ts": cfg["TEST_START"] + pd.to_timedelta([0, 1, 0, 1], unit="h"), "ev": [0, 1, 0, 0],
    })
    full = make_window(historical, events, "test")
    sample = make_window(historical, events[events.visitor == 1], "sample")
    full_hash = holdout_fingerprint(full)
    sample_fingerprints = tracking.evaluation_cohort_fingerprints(sample)

    with tracking.training_run(cfg) as production:
        pass
    with tracking.investigation_run(cfg, "Synthetic split") as investigation:
        tracking.log_investigation_result(
            params={"evaluation_cohort": "sampled_visitors"},
            metrics={"Random": {"recall@20": 0.5, "cold seed": float("nan")}},
            fingerprints={"production_holdout_sha256": full_hash, **sample_fingerprints},
        )

    run = client.get_run(investigation.info.run_id)
    experiment = client.get_experiment_by_name("retailrocket-investigations")
    assert run.info.experiment_id == experiment.experiment_id
    assert run.info.experiment_id != production.info.experiment_id
    assert run.info.status == "FINISHED"
    assert run.info.run_name == "Synthetic split"
    assert run.data.params["evaluation_cohort"] == "sampled_visitors"
    assert run.data.metrics == {"random/recall_20": 0.5}
    assert json.loads(run.data.tags["undefined_metrics"]) == ["random/cold_seed"]
    assert run.data.tags["run_type"] == "investigation"
    assert run.data.tags["git_commit"] == tracking.git_lineage()["git_commit"]
    assert run.data.tags["git_dirty"] == tracking.git_lineage()["git_dirty"]
    assert run.data.tags["production_holdout_sha256"] == full_hash
    assert run.data.tags["evaluation_cohort_sha256"] == holdout_fingerprint(sample) != full_hash
    assert tracking.evaluation_cohort_fingerprints(full)["evaluation_cohort_sha256"] == full_hash
    assert all(run.data.tags[key] == value for key, value in sample_fingerprints.items())
    assert "gate_passed" not in run.data.tags
    assert "model_uri" not in run.data.tags
    assert not client.list_artifacts(run.info.run_id)
    assert not client.search_registered_models()


@pytest.mark.parametrize("score, passed", [(0.25, "true"), (0.24, "false")])
def test_run_logging_and_model_parity(local_tracking, tmp_path, monkeypatch, score, passed):
    cfg, client = local_tracking
    items = np.array([10, 20, 30, 40])
    serve_kwargs = {
        "knn": SimpleNamespace(items=items, S=csr_matrix([
            [0., 0.9, 0.4, 0.], [0.9, 0., 0., 0.8], [0.4, 0., 0., 0.], [0., 0.8, 0., 0.],
        ])),
        "pos": pd.Series(range(len(items)), index=items), "cat_test": {99: 1},
        "top_leaf": {1: [50]}, "top_par": {2: [60]}, "parent": {1: 2},
        "pop_list": [10, 20, 30, 40, 50, 60], "w_hist": 0.75, "cfg": {"N_SLOTS": 3},
    }
    path = tmp_path / "example.joblib"
    bundle = {"serve_kwargs": serve_kwargs, "model_version": path.stem}
    marked_secret = "sensitive-cache-key-identifier"
    selected = "item-kNN + category context"
    fingerprints = {name: "a" * 64 for name in (
        "events_sha256", "properties_sha256", "property_snapshot_sha256", "category_tree_sha256", "holdout_sha256",
        "validation_fit_sha256", "final_fit_sha256",
    )}
    metrics = {
        "validation": {"popularity · 7 days": {"recall@20": 0.01}},
        "test": {selected: {
            "recall@20": score, "NDCG@20": 0.15, "recall@20 · returning": 0.31,
            "recall@20 · cold seed": float("nan"), "hit rate · cold items": float("inf"),
        }},
        "windows": {
            "validation": dict.fromkeys(tracking.SIZE_FIELDS, 100),
            "test": dict.fromkeys(tracking.SIZE_FIELDS, 200),
        },
        "test_target_share_known_to_knn": 0.75,
    }
    metadata = {
        "model_version": path.stem, "selected_model": selected,
        "configuration": {**{name: cfg[name] for name in tracking.PARAMETERS}, "PSEUDONYM_KEY": marked_secret},
        "temporal_protocol": {"observed_event_start": "2015-05-03 00:00:00"},
        "training_windows": {
            "validation": {"effective_train_start": "2015-05-03 00:00:00", "train_cutoff": "2015-08-21 00:00:00"},
            "final": {"effective_train_start": "2015-05-03 00:00:00", "train_cutoff": "2015-09-04 00:00:00"},
        },
        "selected_parameters": {"POP_DAYS": 7, "W_HIST": 0.75},
        "dataset_sizes": {"event_rows": 300, "property_rows": 250, "category_rows": 20},
        "model_shape": {"training_visitors": 80},
        "fingerprints": fingerprints, "durations": {"test_knn_fit_seconds": 1.5},
        "data_loading": {"events": {"key_id": marked_secret}}, "output_directory": marked_secret,
    }
    metadata_path = path.with_suffix(".metadata.json")
    calls = []

    def fake_training(cfg):
        active = mlflow.active_run()
        assert active is not None
        calls.append(active.info.run_id)
        joblib.dump(bundle, path)
        path.with_suffix(".metrics.json").write_text(json.dumps(train._json_safe(metrics), allow_nan=False))
        metadata_path.write_text(json.dumps(train._json_safe(metadata)))
        return path

    monkeypatch.setattr(train, "load_config", lambda **kwargs: cfg)
    monkeypatch.setattr(train, "_run_training", fake_training)
    train.main([])
    assert len(calls) == 1
    run = client.get_run(calls[0])
    assert run.info.status == "FINISHED"
    assert run.data.params["seed"] == str(cfg["SEED"])
    assert run.data.params["event_weight"] == "[1.0, 2.0, 3.0]"
    assert run.data.params["pop_days"] == "7"
    assert run.data.params["w_hist"] == "0.75"
    assert run.data.params["test/evaluation_events"] == "200"
    assert run.data.params["dataset/event_rows"] == "300"
    assert run.data.params["knn/training_visitors"] == "80"
    assert run.data.params["observed_event_start"] == "2015-05-03 00:00:00"
    assert run.data.params["train_start"] == "None"
    for window, bounds in metadata["training_windows"].items():
        for name, value in bounds.items():
            assert run.data.params[f"{window}/{name}"] == value
    assert run.data.metrics["validation/popularity_7_days/recall_20"] == 0.01
    assert run.data.metrics["holdout/item_knn_category_context/recall_20"] == score
    assert run.data.metrics["holdout/item_knn_category_context/recall_20_returning"] == 0.31
    assert run.data.metrics["duration/test_knn_fit_seconds"] == 1.5
    assert json.loads(run.data.tags["undefined_metrics"]) == [
        "holdout/item_knn_category_context/hit_rate_cold_items", "holdout/item_knn_category_context/recall_20_cold_seed",
    ]
    assert run.data.tags["gate_metric"] == "recall@20"
    assert run.data.tags["gate_threshold"] == "0.25"
    assert run.data.tags["gate_passed"] == passed
    assert run.data.tags["local_model_version"] == path.stem
    assert run.data.tags["mlflow_run_id"] == run.info.run_id
    assert all(run.data.tags[name] == value for name, value in fingerprints.items())
    assert run.data.tags["git_commit"] == tracking.git_lineage()["git_commit"]
    assert not client.search_registered_models()

    model_uri = run.data.tags["model_uri"]
    assert model_uri.startswith("models:/m-")
    assert json.loads(metadata_path.read_text())["mlflow"] == {"run_id": run.info.run_id, "model_uri": model_uri}
    uploaded = Path(client.download_artifacts(run.info.run_id, metadata_path.name)).read_text()
    assert marked_secret not in uploaded
    assert json.loads(uploaded)["mlflow"]["model_uri"] == model_uri
    uploaded_metrics = Path(client.download_artifacts(run.info.run_id, path.with_suffix(".metrics.json").name))
    assert json.loads(uploaded_metrics.read_text()) == train._json_safe(metrics)

    model = mlflow.pyfunc.load_model(model_uri)
    requests = pd.DataFrame({"seed": [10, 10, 99, 123], "history": [[20], [], None, []]})
    expected = [serve(seed, history or (), **serve_kwargs) for seed, history in requests.itertuples(index=False)]
    assert model.predict(requests)["recommendations"].tolist() == expected
    assert model.predict(pd.DataFrame({"seed": [10]}))["recommendations"].tolist() == [expected[1]]

    if passed == "true":
        model_dir = Path(mlflow.artifacts.download_artifacts(model_uri))
        assert {file.name for file in (model_dir / "code" / "recs").iterdir() if file.is_file()} == {
            "__init__.py", "serve.py",
        }
        requirements = (model_dir / "requirements.txt").read_text().splitlines()
        assert "mlflow-skinny==3.17.2" in requirements
        output = subprocess.check_output([
            sys.executable, "-I", "-c",
            "import json, sys, mlflow, pandas as pd; "
            "model = mlflow.pyfunc.load_model(sys.argv[1]); "
            "from recs import serve; "
            "assert '/code/recs/serve.py' in serve.__file__; "
            "print(json.dumps(model.predict(pd.DataFrame({'seed': [10, 99], 'history': [[20], []]}))"
            "['recommendations'].tolist()))",
            str(model_dir),
        ], cwd=tmp_path, text=True)
        assert json.loads(output) == [expected[0], expected[2]]
