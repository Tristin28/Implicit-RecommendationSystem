import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
import math
import os
from pathlib import Path
import time
from dotenv import load_dotenv

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from recs.category import category_lookups
from recs.config import load_config
from recs.data import frame_sha256, load_category_tree, load_events, load_properties
from recs.evaluation import evaluate
from recs.models.knn import fit_knn, knn_cands
from recs.models.popularity import popularity
from recs.properties import at_event_time
from recs.recommend import cf_plus_category, recommend
from recs.serve import serving_tables
from recs.window import make_window, verify_holdout, HoldoutChangedError
from recs.logging_setup import setup_logging
from recs.parity import check_batch_request_parity
from recs.tracking import log_training_result, training_run


logger = logging.getLogger(__name__)


def _json_safe(value):
    """Convert configuration/metric values to strict JSON, including empty segments."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, (Path, pd.Timestamp, datetime)):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _window_summary(w, fit_events, evaluation_events):
    """Counts and segment shares reported for each notebook evaluation window."""
    return {
        "training_events": len(fit_events),
        "evaluation_events": evaluation_events,
        "active_visitors": w.n_active,
        "scored_visitors": len(w.vis),
        "returning_visitor_share": w.vis.returning.mean(),
        "cold_seed_share": w.vis.seed_cold.mean(),
        "target_items": len(w.tg),
        "cold_target_share": w.tg.cold.mean(),
        "carted_or_bought_targets": w.tg.cart.sum(),
    }


def _fitting_events(history, train_start, name):
    events = history if train_start is None else history[history.ts >= train_start]
    if events.empty:
        raise ValueError(f"No fitting events in the {name} training window.")
    return events


def _run_training(cfg=None, *, output_dir=None):
    """Coordinate existing module functions; write outputs only when invoked."""
    if cfg is None:
        cfg = load_config()

    train_start = cfg.get("TRAIN_START")
    valid_start, test_start, data_end = cfg["VALID_START"], cfg["TEST_START"], cfg["DATA_END"]
    if train_start is not None and train_start >= valid_start:
        raise ValueError("Training start must precede the validation cutoff (VALID_START).")

    if output_dir is None:
        output_dir = os.environ.get("MODEL_DIR", cfg["MODEL_DIR"])

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    secret = os.environ.get("RETAILROCKET_PSEUDONYM_KEY")
    if not secret:
        raise ValueError("RETAILROCKET_PSEUDONYM_KEY must be set in the environment or .env file.")
    cfg = {**cfg, "PSEUDONYM_KEY": secret.encode()}
    del secret

    np.random.seed(cfg["SEED"])
    durations = {}
    with threadpool_limits(limits=cfg["N_JOBS"]):
        logger.info("Loading events, properties, and category hierarchy")
        stage_started = time.perf_counter()
        ev, ev_meta = load_events(cfg)
        props, prop_meta = load_properties(cfg)
        tree = load_category_tree(cfg)
        ev["cat"] = at_event_time("categoryid", props=props, ev=ev)
        ev["avail"] = at_event_time("available", props=props, ev=ev).astype(np.int8)
        durations["data_preparation_seconds"] = time.perf_counter() - stage_started

        val_mask = (ev.ts >= valid_start) & (ev.ts < test_start)
        test_mask = (ev.ts >= test_start) & (ev.ts < data_end)
        val_history = ev[ev.ts < valid_start]
        test_history = ev[ev.ts < test_start]
        val_fit = _fitting_events(val_history, train_start, "validation")
        test_fit = _fitting_events(test_history, train_start, "final")
        # Full pre-cutoff histories define evaluation context, exclusions, and targets.
        val = make_window(val_history, ev[val_mask], "validation")
        test = make_window(test_history, ev[test_mask], "test")
        windows = {"validation": _window_summary(val, val_fit, int(val_mask.sum())),
                   "test": _window_summary(test, test_fit, int(test_mask.sum()))}
        holdout_sha256 = verify_holdout(test, cfg["HOLDOUT_SHA256"])
        snapshot_sha256 = frame_sha256(props[props.ts <= test_start])

        logger.info("Selecting popularity look-back and history weight on validation")
        stage_started = time.perf_counter()
        val_rows = {}
        for days in cfg["POP_WINDOWS_DAYS"]:
            pop = popularity(val_fit, valid_start, days, cfg=cfg)
            rec = recommend(val, [], pop, cfg=cfg)
            val_rows[f"popularity · {days or 'all'} days"] = evaluate(val, rec, cfg=cfg)[0]
        # max() preserves the notebook's first-in-configuration tie behaviour.
        pop_days = max(
            cfg["POP_WINDOWS_DAYS"],
            key=lambda d: val_rows[f"popularity · {d or 'all'} days"]["recall@20"],
        )
        pop_val = popularity(val_fit, valid_start, pop_days, cfg=cfg)
        fit_started = time.perf_counter()
        knn_val = fit_knn(val_fit, cfg=cfg)
        durations["validation_knn_fit_seconds"] = time.perf_counter() - fit_started
        for wh in cfg["HISTORY_WEIGHTS"]:
            rec = recommend(val, knn_cands(val, knn_val, wh), pop_val, cfg=cfg)
            val_rows[f"item-kNN · history weight {wh}"] = evaluate(val, rec, cfg=cfg)[0]
        w_hist = max(
            cfg["HISTORY_WEIGHTS"],
            key=lambda wh: val_rows[f"item-kNN · history weight {wh}"]["recall@20"],
        )
        durations["validation_selection_seconds"] = time.perf_counter() - stage_started
        logger.info("Selected popularity window=%s days, history weight=%s", pop_days, w_hist)

        logger.info("Fitting test-cutoff popularity and item-kNN for the hybrid model")
        pop_test = popularity(test_fit, test_start, pop_days, cfg=cfg)
        fit_started = time.perf_counter()
        knn = fit_knn(test_fit, cfg=cfg)
        durations["test_knn_fit_seconds"] = time.perf_counter() - fit_started

        logger.info("Building historical category context and inference lookups")
        stage_started = time.perf_counter()
        parent, root_of = category_lookups(tree)
        base_val, _, _ = cf_plus_category(
            val, knn_val, pop_val, valid_start, valid_start,
            props=props, parent=parent, pop_days=pop_days, w_hist=w_hist, cfg=cfg, fit_events=val_fit,
        )
        val_rows["item-kNN + category context"] = evaluate(val, base_val, cfg=cfg)[0]
        rec, tops_test, cat_test = cf_plus_category(
            test, knn, pop_test, test_start, test_start,
            props=props, parent=parent, pop_days=pop_days, w_hist=w_hist, cfg=cfg, fit_events=test_fit,
        )
        selected_model = "item-kNN + category context"
        test_rows = {selected_model: evaluate(test, rec, cfg=cfg)[0]}
        pos, top_leaf, top_par, pop_list = serving_tables(knn, tops_test, pop_test, cfg=cfg)
        serve_kwargs = {
            "knn": knn,
            "pos": pos,
            "cat_test": cat_test,
            "top_leaf": top_leaf,
            "top_par": top_par,
            "pop_list": pop_list,
            "parent": parent,
            "w_hist": w_hist,
            "cfg": {"N_SLOTS": cfg["N_SLOTS"]},
        }
        matched = check_batch_request_parity(
            test,
            rec,
            serve_kwargs,
            seed=cfg["SEED"],
            sample_size=1000,
        )
        
        logger.info(
            "Batch-request parity: %d/%d exact matches",
            matched,
            matched,
        )
        durations["category_context_seconds"] = time.perf_counter() - stage_started

    model_version = started_at.strftime("task14-%Y%m%dT%H%M%S%fZ")
    artefact_path = output_dir / f"{model_version}.joblib"
    metrics_path = output_dir / f"{model_version}.metrics.json"
    metadata_path = output_dir / f"{model_version}.metadata.json"
    
    bundle = {
        "model_version": model_version,
        "serve_kwargs": serve_kwargs,
        "popularity_ranking": pop_test,
        "category_tops": tops_test,
        "root_of": root_of,
    }
    metrics = {
        "model_version": model_version,
        "validation": val_rows,
        "test": test_rows,
        "windows": windows,
        "test_target_share_known_to_knn": test.tg.itemid.isin(knn.items).mean(),
    }
    recorded_keys = (
        "SEED", "N_JOBS", "KAGGLE_HANDLE", "DATA_DIR", "RAW", "PROCESSED",
        "KEEP_PROPERTIES", "VALID_START", "TEST_START", "DATA_END", "N_SLOTS",
        "EVENT_WEIGHT", "POP_WINDOWS_DAYS", "HISTORY_WEIGHTS", "KNN_NEIGHBOURS",
        "MAX_ITEMS_PER_VISITOR",
    )
    metadata = {
        "model_version": model_version,
        "selected_model": selected_model,
        "started_at_utc": started_at,
        "output_directory": output_dir,
        "config_path": Path(os.environ.get("CONFIG_PATH", "config/config.yaml")).resolve(),
        "configuration": {**{key: cfg[key] for key in recorded_keys}, "TRAIN_START": train_start},
        "selected_parameters": {
            "POP_DAYS": pop_days, "W_HIST": w_hist, "reserved_new_item_slots": 0,
        },
        "temporal_protocol": {
            "validation_train": "ts < VALID_START and (TRAIN_START is null or TRAIN_START <= ts)",
            "validation_evaluation": "VALID_START <= ts < TEST_START",
            "test_train": "ts < TEST_START and (TRAIN_START is null or TRAIN_START <= ts)",
            "test_evaluation": "ts >= TEST_START and ts < DATA_END",
            "category_snapshot_at": test_start,
            "observed_event_start": ev.ts.min(),
            "observed_event_end": ev.ts.max(),
            "refit_on_test_events": False,
        },
        "training_windows": {
            "validation": {"effective_train_start": val_fit.ts.min(), "train_cutoff": valid_start},
            "final": {"effective_train_start": test_fit.ts.min(), "train_cutoff": test_start},
        },
        "fingerprints": {
            "events_sha256": frame_sha256(ev[ev.ts < data_end]),
            "validation_fit_sha256": frame_sha256(val_fit),
            "final_fit_sha256": frame_sha256(test_fit),
            "properties_sha256": frame_sha256(props),
            "holdout_sha256": holdout_sha256,
            "property_snapshot_sha256": snapshot_sha256,
            "category_tree_sha256": frame_sha256(tree),
        },
        "dataset_sizes": {"event_rows": len(test.tr) + int(test_mask.sum()),
                          "property_rows": len(props), "category_rows": len(tree)},
        "data_loading": {"events": ev_meta, "properties": prop_meta},
        "model_shape": {
            "training_visitors": knn.n_visitors, "items": len(knn.items),
            "neighbour_links": knn.S.nnz,
        },
        "library_versions": {
            name: version(name) for name in
            ("numpy", "pandas", "scipy", "pyarrow", "networkx", "joblib", "threadpoolctl")
        },
        "artefacts": {
            "inference": artefact_path.name, "metrics": metrics_path.name,
            "metadata": metadata_path.name,
        },
        "omitted_notebook_work": [
            "PureSVD reference", "cold-slot experiment (serving fixed to zero)",
            "bootstrap interval", "parity/latency measurement", "EDA and plotting",
            "SHACL demonstration", "trap experiments", "monitoring replay", "question layer",
        ],
    }
    durations["training_and_evaluation_seconds"] = time.perf_counter() - started
    logger.info("Saving inference bundle, calculated metrics, and metadata")
    save_started = time.perf_counter()
    joblib.dump(bundle, artefact_path)
    metrics_path.write_text(
        json.dumps(_json_safe(metrics), indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    durations["bundle_and_metrics_save_seconds"] = time.perf_counter() - save_started
    metadata["durations"] = durations
    metadata["completed_at_utc"] = datetime.now(timezone.utc)
    metadata_path.write_text(
        json.dumps(_json_safe(metadata), indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    logger.info(
        "Saved model %s; calculated test recall@20=%s, NDCG@20=%s",
        model_version, test_rows[selected_model]["recall@20"], test_rows[selected_model]["NDCG@20"],
    )
    return artefact_path

def main(argv=None):
    """Run the training process and handle exceptions."""
    parser = argparse.ArgumentParser(description="Train the Retailrocket recommendation model.")
    parser.add_argument("--train-start", metavar="YYYY-MM-DD", help="Include fitting events from this date onward.")
    args = parser.parse_args(argv)
    load_dotenv()
    setup_logging(level=os.environ.get("LOG_LEVEL", "INFO"))
    try:
        cfg = load_config(train_start=args.train_start)
        with training_run(cfg) as run:
            artefact_path = _run_training(cfg)
            if run is not None:
                log_training_result(cfg, run.info.run_id, artefact_path)
        logger.info("Training completed successfully. Artefacts saved at: %s", artefact_path)
    except HoldoutChangedError as e:
        logger.error("%s", e)
        raise SystemExit(2)
    except Exception as e:
        logger.exception("Training failed due to an unexpected error: %s", e)
        raise SystemExit(1)

if __name__ == "__main__":
    main()
