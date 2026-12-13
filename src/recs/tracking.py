"""Record the production training outputs and package the inference bundle."""

from contextlib import contextmanager
from importlib.metadata import version
import json
import logging
import math
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from recs.quality import gate_passes, gate_settings

logger = logging.getLogger(__name__)
PACKAGE_DIR = Path(__file__).resolve().parent
PARAMETERS = (
    "SEED", "N_JOBS", "VALID_START", "TEST_START", "DATA_END", "EVENT_WEIGHT", "N_SLOTS",
    "KNN_NEIGHBOURS", "MAX_ITEMS_PER_VISITOR", "POP_WINDOWS_DAYS", "HISTORY_WEIGHTS",
)
SIZE_FIELDS = ("training_events", "evaluation_events", "active_visitors", "scored_visitors", "target_items")


def git_lineage(directory=PACKAGE_DIR):
    def git(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", *args], cwd=directory,
            capture_output=True, text=True, check=True,
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=normal", "--ignore-submodules=none"))
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}
    return {"git_commit": commit, "git_dirty": str(dirty).lower()}


@contextmanager
def training_run(cfg):
    uri = cfg["MLFLOW_TRACKING_URI"]
    if isinstance(uri, str) and uri.strip().lower() == "none":
        logger.info("MLflow tracking disabled")
        yield None
        return
    if not isinstance(uri, str) or not uri.strip():
        raise ValueError("An MLflow tracking URI is required. Set MLFLOW_TRACKING_URI=none to disable tracking.")

    import mlflow

    mlflow.set_tracking_uri(uri.strip())
    experiment = mlflow.set_experiment(cfg["MLFLOW_EXPERIMENT"])
    tags = {**git_lineage(), "mlflow.source.git.repoURL": ""}
    with mlflow.start_run(experiment_id=experiment.experiment_id, tags=tags, log_system_metrics=False) as run:
        yield run


def _named_metrics(values, prefix=""):
    for label, value in values.items():
        name = re.sub(r"[^a-z0-9.]+", "_", label.lower()).strip("_")
        key = f"{prefix}{name}"
        if isinstance(value, dict):
            yield from _named_metrics(value, f"{key}/")
        else:
            yield key, value


def _log_model(artefact_path, model_name):
    import mlflow
    from mlflow.models import ModelSignature
    from mlflow.types.schema import Array, ColSpec, DataType, Schema

    signature = ModelSignature(
        inputs=Schema([ColSpec(DataType.long, "seed"), ColSpec(Array(DataType.long), "history", required=False)]),
        outputs=Schema([ColSpec(Array(DataType.long), "recommendations")]),
    )
    requirements = [f"{name}=={version(name)}" for name in ("mlflow-skinny", "numpy", "pandas", "scipy", "joblib", "pyarrow")]
    with TemporaryDirectory(prefix="recs-mlflow-code-") as directory:
        code = Path(directory) / "recs"
        code.mkdir()
        for filename in ("__init__.py", "serve.py"):
            shutil.copyfile(PACKAGE_DIR / filename, code / filename)
        return mlflow.pyfunc.log_model(
            name=model_name,
            python_model=str(PACKAGE_DIR / "mlflow_model.py"),
            code_paths=[str(code)],
            artifacts={"bundle": str(artefact_path)},
            signature=signature,
            input_example=[{"seed": 0, "history": []}],
            pip_requirements=requirements,
            tags={"mlflow.source.git.repoURL": ""},
        ).model_uri


def log_training_result(cfg, run_id, artefact_path):
    import mlflow

    metrics_path = artefact_path.with_suffix(".metrics.json")
    metadata_path = artefact_path.with_suffix(".metadata.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    params = {name.lower(): metadata["configuration"][name] for name in PARAMETERS}
    params["observed_event_start"] = metadata["temporal_protocol"]["observed_event_start"]
    params.update({name.lower(): value for name, value in metadata["selected_parameters"].items()})
    params.update({"dataset/" + name: count for name, count in metadata["dataset_sizes"].items()})
    params["knn/training_visitors"] = metadata["model_shape"]["training_visitors"]
    for window, counts in metrics["windows"].items():
        params.update({f"{window}/{name}": counts[name] for name in SIZE_FIELDS})
    mlflow.log_params(params, synchronous=True)

    named_metrics = dict(_named_metrics({
        "validation": metrics["validation"],
        "holdout": metrics["test"],
        "windows": metrics["windows"],
        "holdout_target_share_known_to_knn": metrics["test_target_share_known_to_knn"],
        "duration": metadata["durations"],
    }))
    finite = {name: value for name, value in named_metrics.items() if value is not None and math.isfinite(value)}
    mlflow.log_metrics(finite, synchronous=True)
    tags = {
        **metadata["fingerprints"],
        "local_model_version": metadata["model_version"],
        "mlflow_run_id": run_id,
        "undefined_metrics": json.dumps(sorted(named_metrics.keys() - finite.keys())),
    }
    metric, threshold = gate_settings(cfg)
    score = metrics["test"][metadata["selected_model"]][metric]
    tags.update(gate_metric=metric, gate_threshold=threshold)
    mlflow.set_tags(tags, synchronous=True)
    passed = gate_passes(float("nan") if score is None else score, threshold)
    mlflow.set_tag("gate_passed", str(passed).lower(), synchronous=True)
    mlflow.log_artifact(str(metrics_path))

    model_uri = _log_model(artefact_path, cfg["MLFLOW_MODEL_NAME"])
    mlflow.set_tag("model_uri", model_uri, synchronous=True)
    metadata["mlflow"] = {"run_id": run_id, "model_uri": model_uri}

    # Keep local paths and the cache's key identifier out of the uploaded metadata.
    remote_metadata = {
        key: value for key, value in metadata.items()
        if key not in {"output_directory", "config_path", "configuration", "data_loading"}
    }
    remote_metadata["configuration"] = {name: metadata["configuration"][name] for name in PARAMETERS}
    mlflow.log_dict(remote_metadata, metadata_path.name)
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    logger.info("Recorded MLflow run %s, model %s, gate passed=%s", run_id, model_uri, passed)
