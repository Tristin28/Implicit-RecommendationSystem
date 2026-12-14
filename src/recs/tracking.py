"""Record experiment results and package the production inference bundle."""

from contextlib import contextmanager
from importlib.metadata import version
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from recs.data import frame_sha256
from recs.quality import gate_passes, gate_settings
from recs.window import holdout_fingerprint

logger = logging.getLogger(__name__)
PACKAGE_DIR = Path(__file__).resolve().parent
INVESTIGATIONS_EXPERIMENT = "retailrocket-investigations"
PARAMETERS = (
    "SEED", "N_JOBS", "TRAIN_START", "VALID_START", "TEST_START", "DATA_END", "EVENT_WEIGHT", "N_SLOTS",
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


def training_run(cfg):
    return _tracked_run(cfg)


def investigation_run(cfg, name, *, require_clean=False):
    return _tracked_run(
        cfg, experiment_name=INVESTIGATIONS_EXPERIMENT, run_name=name, tags={"run_type": "investigation"},
        require_clean=require_clean,
    )


@contextmanager
def _tracked_run(cfg, *, experiment_name=None, run_name=None, tags=None, require_clean=False):
    uri = cfg["MLFLOW_TRACKING_URI"]
    if isinstance(uri, str) and uri.strip().lower() == "none":
        logger.info("MLflow tracking disabled")
        yield None
        return
    if not isinstance(uri, str) or not uri.strip():
        raise ValueError("An MLflow tracking URI is required. Set MLFLOW_TRACKING_URI=none to disable tracking.")

    import mlflow

    if experiment_name == INVESTIGATIONS_EXPERIMENT and (mlflow.active_run() or os.environ.get("MLFLOW_RUN_ID")):
        raise RuntimeError("Start the investigation without an active MLflow run or MLFLOW_RUN_ID.")
    lineage = git_lineage()
    if require_clean and (lineage["git_dirty"] != "false" or lineage["git_commit"] == "unknown"):
        raise ValueError("An evidence run requires a clean Git working tree and a known commit.")

    mlflow.set_tracking_uri(uri.strip())
    if experiment_name is None:
        experiment_name = cfg["MLFLOW_EXPERIMENT"]
    experiment = mlflow.set_experiment(experiment_name)
    tags = {**lineage, "mlflow.source.git.repoURL": "", **(tags or {})}
    with mlflow.start_run(
        experiment_id=experiment.experiment_id, run_name=run_name, tags=tags, log_system_metrics=False,
    ) as run:
        yield run


def _named_metrics(values, prefix=""):
    for label, value in values.items():
        name = re.sub(r"[^a-z0-9.]+", "_", label.lower()).strip("_")
        key = f"{prefix}{name}"
        if isinstance(value, dict):
            yield from _named_metrics(value, f"{key}/")
        else:
            yield key, value


def _log_metrics(values, *, step=None):
    import mlflow

    named_metrics = dict(_named_metrics(values))
    finite = {name: value for name, value in named_metrics.items() if value is not None and math.isfinite(value)}
    if finite:
        mlflow.log_metrics(finite, step=step, synchronous=True)
    return {"undefined_metrics": json.dumps(sorted(named_metrics.keys() - finite.keys()))}


def evaluation_cohort_fingerprints(window):
    """Hash the scored seeds/targets using the holdout protocol, plus context and segment flags."""
    return {
        "evaluation_cohort_sha256": holdout_fingerprint(window),
        "evaluation_visitors_sha256": frame_sha256(window.vis),
        "evaluation_targets_sha256": frame_sha256(window.tg),
        "evaluation_history_sha256": frame_sha256(window.hist),
    }


def log_investigation_result(*, params, metrics, fingerprints, weekly_metrics=()):
    """Log aggregate diagnostics on the active investigation run."""
    import mlflow

    mlflow.log_params(params, synchronous=True)
    mlflow.set_tags({**fingerprints, **_log_metrics(metrics)}, synchronous=True)
    for step, values in weekly_metrics:
        _log_metrics(values, step=step)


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
    for window, bounds in metadata["training_windows"].items():
        params.update({f"{window}/{name}": value for name, value in bounds.items()})
    params.update({name.lower(): value for name, value in metadata["selected_parameters"].items()})
    params.update({"dataset/" + name: count for name, count in metadata["dataset_sizes"].items()})
    params["knn/training_visitors"] = metadata["model_shape"]["training_visitors"]
    for window, counts in metrics["windows"].items():
        params.update({f"{window}/{name}": counts[name] for name in SIZE_FIELDS})
    mlflow.log_params(params, synchronous=True)

    metric_tags = _log_metrics({
        "validation": metrics["validation"],
        "holdout": metrics["test"],
        "windows": metrics["windows"],
        "holdout_target_share_known_to_knn": metrics["test_target_share_known_to_knn"],
        "duration": metadata["durations"],
    })
    tags = {
        **metadata["fingerprints"],
        "local_model_version": metadata["model_version"],
        "mlflow_run_id": run_id,
        **metric_tags,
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
