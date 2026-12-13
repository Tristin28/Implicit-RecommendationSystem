from datetime import date
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
import yaml

def _parse_train_start(value):
    if value is None:
        return None
    value = str(value)
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("Training start must be a date in YYYY-MM-DD format.")
    try:
        return pd.Timestamp(date.fromisoformat(value))
    except ValueError as exc:
        raise ValueError("Training start must be a valid calendar date in YYYY-MM-DD format.") from exc


def load_config(path=None, *, train_start=None):
    if path is None:
        #Recall if the environment variable is not set then the default path assumes that from the cwd there is a config/config.yaml file
        path = path or os.environ.get("CONFIG_PATH", "config/config.yaml")

    path = Path(path).resolve()

    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    data_dir = Path(os.environ.get("DATASETS_TASKS_DATA", raw["data"]["data_dir"])).resolve()
    mlflow = raw.get("mlflow", {})
    if train_start is None:
        train_start = raw.get("training", {}).get("train_start")

    cfg = {
        "SEED": raw["general"]["seed"],
        "N_JOBS": raw["general"]["n_jobs"],
        "KAGGLE_HANDLE": raw["data"]["kaggle_handle"],
        "DATA_DIR": data_dir,
        "RAW": data_dir / "raw" / "retailrocket",
        "PROCESSED": data_dir / "processed",
        "KEEP_PROPERTIES": list(raw["data"]["keep_properties"]),
        "TRAIN_START": _parse_train_start(train_start),
        "VALID_START": pd.Timestamp(raw["evaluation"]["valid_start"]),
        "TEST_START": pd.Timestamp(raw["evaluation"]["test_start"]),
        "DATA_END": pd.Timestamp(raw["evaluation"]["data_end"]),
        "FREEZE_DATE": pd.Timestamp(raw["evaluation"]["freeze_date"]),
        "N_SLOTS": raw["model"]["n_slots"],
        "EVENT_WEIGHT": np.asarray(raw["model"]["event_weight"], dtype=float),
        "POP_WINDOWS_DAYS": tuple(raw["model"]["pop_windows_days"]),
        "KNN_NEIGHBOURS": raw["model"]["knn_neighbours"],
        "HISTORY_WEIGHTS": tuple(raw["model"]["history_weights"]),
        "MAX_ITEMS_PER_VISITOR": raw["model"]["max_items_per_visitor"],
        "MF_RANK": raw["model"]["mf_rank"],
        "MF_MIN_ITEM_VISITORS": raw["model"]["mf_min_item_visitors"],
        "NEW_ITEM_SLOTS": tuple(raw["business_logic"]["new_item_slots"]),
        "NEW_ITEM_VALUE": raw["business_logic"]["new_item_value"],
        "SERIES": list(raw["plotting"]["series"]),
        "INK": raw["plotting"]["ink"],
        "MUTED": raw["plotting"]["muted"],
        "GRID": raw["plotting"]["grid"],
        "MODEL_DIR": raw["paths"]["model_dir"],
        "HOLDOUT_SHA256": raw["evaluation"]["holdout_sha256"],
        "GATE_METRIC": raw["evaluation"]["gate_metric"],
        "GATE_THRESHOLD": raw["evaluation"]["gate_threshold"],
        "MLFLOW_TRACKING_URI": os.environ.get("MLFLOW_TRACKING_URI", mlflow.get("tracking_uri", "none")),
        "MLFLOW_EXPERIMENT": mlflow.get("experiment", "retailrocket-recs"),
        "MLFLOW_MODEL_NAME": mlflow.get("model_name", "retailrocket-recs"),
    }

    return cfg
