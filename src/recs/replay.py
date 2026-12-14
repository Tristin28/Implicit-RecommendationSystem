"""Section 6 weekly replay of frozen and expanding-history recommenders."""

from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from recs.category import category_cands, category_lookups, category_tops
from recs.data import frame_sha256
from recs.evaluation import evaluate
from recs.models.knn import fit_knn, knn_cands
from recs.models.popularity import popularity
from recs.monitoring import WEEK_FREQ, incomplete_boundary_weeks
from recs.parity import check_batch_request_parity
from recs.recommend import recommend
from recs.serve import serving_tables
from recs.tracking import evaluation_cohort_fingerprints
from recs.window import make_window

# The original August validation selections, fixed for the retrospective replay.
POP_DAYS = 14
HISTORY_WEIGHT = 0.25
METRICS = {"recall_at_20": "recall@20", "ndcg_at_20": "NDCG@20"}
MODELS = ("knn", "hybrid")
REPLAY_EVENT_COLUMNS = ["ts", "visitor", "ev", "itemid"]


@dataclass(frozen=True)
class WeeklyReplay:
    weekly: pd.DataFrame
    fits: pd.DataFrame
    summary: pd.DataFrame
    configuration: dict
    elapsed_seconds: float


@dataclass(frozen=True)
class _FittedModels:
    knn: SimpleNamespace
    pop: pd.Index
    tops: dict
    categories: pd.Series
    serve_kwargs: dict


def _fit_models(w, cutoff, *, props, parent, cfg):
    started = perf_counter()
    knn = fit_knn(w.tr, cfg=cfg)
    knn_seconds = perf_counter() - started

    started = perf_counter()
    pop = popularity(w.tr, cutoff, POP_DAYS, cfg=cfg)
    popularity_seconds = perf_counter() - started

    started = perf_counter()
    tops, categories = category_tops(
        w, cutoff, cutoff, props=props, parent=parent, pop_days=POP_DAYS, cfg=cfg,
    )
    pos, top_leaf, top_par, pop_list = serving_tables(knn, tops, pop, cfg=cfg)
    serve_kwargs = dict(knn=knn, pos=pos, cat_test=categories, top_leaf=top_leaf, top_par=top_par,
                        pop_list=pop_list, parent=parent, w_hist=HISTORY_WEIGHT,
                        cfg={"N_SLOTS": cfg["N_SLOTS"]})
    category_seconds = perf_counter() - started

    fit = {
        "fit_cutoff": cutoff,
        "category_as_of": cutoff,
        "first_fit_event": w.tr.ts.min(),
        "last_fit_event": w.tr.ts.max(),
        "fit_events": len(w.tr),
        "knn_items": len(knn.items),
        "knn_visitors": knn.n_visitors,
        "knn_links": knn.S.nnz,
        "category_mapped_items": len(categories),
        "knn_fit_seconds": knn_seconds,
        "popularity_fit_seconds": popularity_seconds,
        "category_and_serving_tables_seconds": category_seconds,
        "total_fit_seconds": knn_seconds + popularity_seconds + category_seconds,
    }
    return _FittedModels(knn, pop, tops, categories, serve_kwargs), fit


def _score_models(w, model, *, cfg):
    known = w.tg.itemid.isin(model.knn.items)
    scores = {
        "known_target_count": int(known.sum()),
        "known_target_share": known.mean(),
        "hybrid_parity_visitors": 0,
    }
    if w.vis.empty:
        scores.update({f"{name}_{metric}": np.nan for name in MODELS for metric in METRICS})
        return scores

    knn_candidates = knn_cands(w, model.knn, HISTORY_WEIGHT)
    knn = recommend(w, knn_candidates, model.pop, cfg=cfg)
    hybrid = recommend(
        w, knn_candidates + category_cands(w, model.tops, model.categories, parent=model.serve_kwargs["parent"]),
        model.pop, cfg=cfg,
    )
    for name, recs in (("knn", knn), ("hybrid", hybrid)):
        ranking, _, _ = evaluate(w, recs, cfg=cfg)
        scores.update({f"{name}_{metric}": ranking[key] for metric, key in METRICS.items()})
    scores["hybrid_parity_visitors"] = check_batch_request_parity(
        w, hybrid, model.serve_kwargs, seed=cfg["SEED"],
    )
    return scores


def _performance_differences(row, baseline):
    changes = {}
    for model in MODELS:
        for metric in METRICS:
            suffix = f"{model}_{metric}"
            frozen = row[f"frozen_{suffix}"]
            first = baseline[f"frozen_{suffix}"]
            changes[f"frozen_{suffix}_change"] = frozen - first
            changes[f"frozen_{suffix}_relative_change"] = (frozen - first) / first if first > 0 else np.nan
            changes[f"refit_minus_frozen_{suffix}"] = row[f"refit_{suffix}"] - frozen
    return changes


def summarize_weekly_replay(weekly):
    """Report unweighted weekly means and summed evaluation counts by period."""
    complete = weekly.loc[~weekly.incomplete_boundary_week]
    counts = ["evaluated_visitors", "evaluation_targets"]
    metrics = [
        f"{policy}_{column}"
        for policy in ("frozen", "refit")
        for column in ("known_target_share", *(f"{model}_{metric}" for model in MODELS for metric in METRICS))
    ]
    baseline = weekly[metrics].head(1).mean()
    complete_baseline = complete[metrics].head(1).mean()
    periods = (
        ("first_week", weekly.head(1), baseline),
        ("last_four_weeks", weekly.tail(4), baseline),
        ("all_weeks", weekly, baseline),
        ("complete_weeks", complete, complete_baseline),
        ("last_four_complete_weeks", complete.tail(4), complete_baseline),
    )
    rows = []
    for period, weeks, first in periods:
        means = weeks[metrics].mean()
        rows.append({
            "period": period,
            "weeks": len(weeks),
            "weeks_with_targets": int(weeks.evaluation_targets.gt(0).sum()),
            "first_week": weeks.index.min(),
            "last_week": weeks.index.max(),
            **weeks[counts].sum().to_dict(),
            **means.to_dict(),
            **_performance_differences(means, first),
        })
    return pd.DataFrame(rows).set_index("period")


def weekly_performance_replay(ev, *, props, tree, cfg) -> WeeklyReplay:
    """Replay both recommenders from the freeze Monday up to the exclusive DATA_END.

    Each week uses a single seeded evaluation window with full pre-week request
    history. Its training interactions act as the weekly fit input; the first
    fit also supplies the frozen state. The production TRAIN_START setting has no
    effect on this expanding-history investigation. Props must be time-sorted.
    """
    freeze, end = cfg["FREEZE_DATE"], cfg["DATA_END"]
    if freeze != freeze.to_period(WEEK_FREQ).start_time or end <= freeze:
        raise ValueError("The replay needs a Monday midnight freeze date before DATA_END.")
    if cfg["N_SLOTS"] != 20:
        raise ValueError("The historical replay requires 20 recommendation slots.")

    started = perf_counter()
    events = ev.loc[ev.ts < end]
    parent, _ = category_lookups(tree)
    weeks = pd.period_range(freeze, end - pd.Timedelta(nanoseconds=1), freq=WEEK_FREQ, name="week")
    incomplete = incomplete_boundary_weeks(weeks, events.ts)
    rows, fits = [], []
    with threadpool_limits(limits=cfg["N_JOBS"]):
        for week, boundary in zip(weeks, incomplete):
            cutoff = week.start_time
            evaluation_end = min((week + 1).start_time, end)
            evaluation = events.loc[(events.ts >= cutoff) & (events.ts < evaluation_end)]
            w = make_window(events.loc[events.ts < cutoff], evaluation, str(week))
            fresh, fit = _fit_models(w, cutoff, props=props, parent=parent, cfg=cfg)
            refit_scores = _score_models(w, fresh, cfg=cfg)
            first_week = cutoff == freeze
            if first_week:
                frozen = fresh
                frozen_scores = refit_scores
            else:
                frozen_scores = _score_models(w, frozen, cfg=cfg)

            cohort = evaluation_cohort_fingerprints(w)
            rows.append({
                "evaluation_end_exclusive": evaluation_end,
                "incomplete_boundary_week": boundary,
                "evaluation_events": len(evaluation),
                "evaluated_visitors": len(w.vis),
                "evaluation_targets": len(w.tg),
                "cohort_sha256": cohort.pop("evaluation_cohort_sha256"),
                **cohort,
                **{f"frozen_{key}": value for key, value in frozen_scores.items()},
                **{f"refit_{key}": value for key, value in refit_scores.items()},
            })
            fits.append({
                "used_by_frozen": first_week,
                "fit_events_sha256": frame_sha256(w.tr[REPLAY_EVENT_COLUMNS]),
                **fit,
            })
            del fresh  # Retain only the frozen state when fitting the next week.

    weekly = pd.DataFrame(rows, index=weeks)
    differences = pd.DataFrame(
        [_performance_differences(row, rows[0]) for row in rows], index=weeks,
    )
    weekly = weekly.join(differences)
    configuration = {
        "freeze_date": freeze.isoformat(),
        "data_end_exclusive": end.isoformat(),
        "week_frequency": WEEK_FREQ,
        "fit_history": "all interactions strictly before the fitting cutoff",
        "category_snapshot_rule": "latest item category at or before the fitting cutoff",
        "popularity_lookback_days": POP_DAYS,
        "history_weight": HISTORY_WEIGHT,
        "parameter_selection": "original August validation period",
        "slots": cfg["N_SLOTS"],
        "reserved_new_item_slots": 0,
        "event_weight": list(cfg["EVENT_WEIGHT"]),
        "knn_neighbours": cfg["KNN_NEIGHBOURS"],
        "max_items_per_visitor": cfg["MAX_ITEMS_PER_VISITOR"],
        "seed": cfg["SEED"],
        "n_jobs": cfg["N_JOBS"],
    }
    return WeeklyReplay(
        weekly, pd.DataFrame(fits, index=weeks), summarize_weekly_replay(weekly),
        configuration, perf_counter() - started,
    )
