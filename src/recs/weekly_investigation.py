"""Align, visualise and track the historical weekly monitoring investigation."""

from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from recs.category import category_lookups
from recs.data import frame_sha256, load_category_tree, load_events, load_properties
from recs.monitoring import PSI_REFERENCE_WEEKS, PSI_SMOOTHING, WEEK_FREQ, weekly_input_monitoring
from recs.replay import REPLAY_EVENT_COLUMNS, WeeklyReplay, weekly_performance_replay
from recs.tracking import git_lineage, investigation_run, log_investigation_result
from recs.window import make_window, verify_holdout

if TYPE_CHECKING:
    from matplotlib.figure import Figure

RUN_NAME = "Task 5 - Weekly drift and model performance replay"
STEP_POLICY = "Zero-based calendar weeks from the earliest observed monitoring or replay Monday; gaps retain a step."
BOUNDARY = "incomplete_boundary_week"
PSI_COLUMNS = ["psi_event", "psi_frozen"]


@dataclass(frozen=True)
class WeeklyInvestigation:
    weekly_drift: pd.DataFrame
    replay: WeeklyReplay
    combined: pd.DataFrame
    figure: "Figure"
    run_id: str | None
    production_holdout_sha256: str


def _validate_weeks(index):
    if not isinstance(index, pd.PeriodIndex) or index.freqstr != WEEK_FREQ:
        raise ValueError(f"Expected a {WEEK_FREQ} PeriodIndex for weekly results.")
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Weekly periods must be present, unique and in chronological order.")


def align_weekly_results(weekly_drift, weekly_performance, *, freeze_date, data_end):
    """Align the replay calendar and keep any unobserved, zero-event weeks."""
    for frame in (weekly_drift, weekly_performance):
        _validate_weeks(frame.index)
        if frame[BOUNDARY].isna().any() or not pd.api.types.is_bool_dtype(frame[BOUNDARY]):
            raise ValueError("Every supplied weekly row must have a boolean incomplete boundary flag.")

    expected = pd.period_range(freeze_date, data_end - pd.Timedelta(nanoseconds=1), freq=WEEK_FREQ, name="week")
    if not weekly_performance.index.equals(expected):
        raise ValueError("Performance weeks must cover the entire configured replay calendar.")

    replay_drift = weekly_drift.loc[weekly_drift.index >= freeze_date.to_period(WEEK_FREQ)]
    if not replay_drift.index.isin(expected).all():
        raise ValueError("Monitoring contains weeks beyond the configured replay calendar.")
    monitoring_available = expected.isin(replay_drift.index)
    counts = weekly_performance.evaluation_events
    if not counts.loc[~monitoring_available].eq(0).all():
        raise ValueError("Missing monitoring for a replay week with evaluation events.")
    matched = weekly_performance.loc[replay_drift.index]
    if not matched.evaluation_events.eq(replay_drift.events).all():
        raise ValueError("Monitoring and replay event counts disagree for the same week.")
    if not matched[BOUNDARY].eq(replay_drift[BOUNDARY]).all():
        raise ValueError("Monitoring and replay incomplete boundary flags disagree.")

    combined = weekly_performance.join(replay_drift.drop(columns=BOUNDARY), how="left")
    return combined.assign(monitoring_available=monitoring_available)


def metric_step_mapping(monitoring_weeks, replay_weeks):
    """Give monitoring and replay the same step for each calendar week."""
    for index in (monitoring_weeks, replay_weeks):
        _validate_weeks(index)
    weeks = monitoring_weeks.union(replay_weeks)
    calendar = pd.period_range(weeks.min(), weeks.max(), freq=WEEK_FREQ, name="week")
    return pd.DataFrame({
        "step": range(len(calendar)),
        "week_start": calendar.start_time,
        "week_end_exclusive": (calendar + 1).start_time,
        "has_monitoring": calendar.isin(monitoring_weeks),
        "has_replay": calendar.isin(replay_weeks),
    }, index=calendar)


def combined_monitoring_figure(combined, *, cfg):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 8.5), layout="constrained")
    fig.suptitle("Weekly input drift and recommendation performance", fontsize=16, fontweight="bold")
    mondays = combined.index.start_time
    definitions = (
        ("Category mix drift", "Population Stability Index", PSI_COLUMNS, ["As of event", "Frozen categories"]),
        ("Hybrid recommendation performance", "Recall@20",
         ["refit_hybrid_recall_at_20", "frozen_hybrid_recall_at_20"], ["Weekly refit", "Frozen"]),
        ("Known-target coverage", "Targets in item-kNN vocabulary",
         ["refit_known_target_share", "frozen_known_target_share"], ["Weekly refit", "Frozen"]),
    )
    for ax, (title, ylabel, columns, labels) in zip(axes, definitions):
        for i, week in enumerate(combined.index[combined[BOUNDARY]]):
            ax.axvspan(week.start_time, (week + 1).start_time, color=cfg["MUTED"], alpha=0.16,
                       label="Incomplete boundary week" if i == 0 else None)
        for column, label, colour, style in zip(columns, labels, cfg["SERIES"], ("-o", "--s")):
            ax.plot(mondays, combined[column], style, label=label, color=colour, lw=1.8, ms=4)
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=cfg["GRID"], linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    for ax in axes[1:]:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[-1].set_xticks(mondays, labels=mondays.strftime("%d %b"), rotation=35, ha="right")
    fig.supxlabel(
        "Week starting Monday\n\n"
        "Item-kNN and hybrid share the item-kNN vocabulary. Coverage measures membership in this vocabulary only.\n"
        "Hybrid candidates can also come from category context and popularity.",
        fontsize=9,
    )
    return fig


def _configuration(replay, cfg):
    return {
        **replay.configuration,
        "week_definition": "Monday 00:00 inclusive to next Monday 00:00 exclusive, dataset timestamps",
        "psi_reference_start": (cfg["FREEZE_DATE"] - pd.Timedelta(weeks=PSI_REFERENCE_WEEKS)).isoformat(),
        "psi_reference_end_exclusive": cfg["FREEZE_DATE"].isoformat(),
        "psi_reference_weeks": PSI_REFERENCE_WEEKS,
        "psi_smoothing": PSI_SMOOTHING,
        "psi_reference_method": "Separate unweighted mean of weekly known-root view distributions for each series",
        "psi_unknown_categories": "Exclude views without a known taxonomy root; coverage uses all views as denominator",
        "psi_undefined": "No eligible views in the week or in any of the reference weeks",
        "psi_category_snapshots": "Latest at or before each event versus latest at or before freeze (also before freeze)",
        "production_holdout_start": cfg["TEST_START"].isoformat(),
        "frozen_policy": "Reuse freeze Monday fit, popularity, categories, rankings and serving tables in every week",
        "weekly_refit_policy": "Expand history through each Monday cutoff (exclusive); share first fit with frozen policy",
        "parameter_selection": "Original 2015-08-21 to 2015-09-04 exclusive validation; applied retrospectively",
        "evaluation_protocol": "First event seed, full pre-week history and shared eligible targets; exclusive DATA_END",
        "incomplete_week_policy": "Retain weeks beyond observed event span; also report summaries of complete weeks",
        "ranking_metric_aggregation": "Mean of per-visitor Recall@20 and NDCG@20 including cold targets",
        "coverage_aggregation": "Known item-kNN targets divided by eligible visitor-target pairs",
        "summary_aggregation": "Unweighted means of available weekly values; sum evaluation counts",
        "summary_baseline": "First replay week, or first complete week for complete-week summaries",
        "frozen_change": "Period frozen mean minus first-week baseline; relative change divides by positive baseline",
        "refit_difference": "Weekly refit mean minus frozen mean",
        "metric_step_policy": STEP_POLICY,
        "fit_duration_policy": "Physical fit durations at each refit week; the initial fit also serves the frozen policy",
    }


def _numeric_rows(frame):
    return frame.select_dtypes(include="number").to_dict(orient="index")


def _weekly_metrics(steps, drift, replay):
    monitoring = _numeric_rows(drift)
    performance = _numeric_rows(replay.weekly)
    fits = _numeric_rows(replay.fits)
    for week, row in steps.iterrows():
        values = {}
        if row.has_monitoring:
            values["monitoring"] = {**monitoring[week], BOUNDARY: int(drift.at[week, BOUNDARY])}
        if row.has_replay:
            values["replay"] = {**performance[week], BOUNDARY: int(replay.weekly.at[week, BOUNDARY])}
            values["weekly_fit"] = {**fits[week], "used_by_frozen": int(replay.fits.at[week, "used_by_frozen"])}
        yield row.step, values


def _psi_peaks(drift, combined):
    peaks = {}
    for scope, table in (("monitoring", drift), ("replay", combined)):
        peaks[scope] = {}
        for label, weeks in (("all_weeks", table), ("complete_weeks", table.loc[~table[BOUNDARY]])):
            peak = {}
            for column in PSI_COLUMNS:
                values = weeks.loc[np.isfinite(weeks[column]), column]
                peak[column] = {
                    "maximum": None if values.empty else float(values.max()),
                    "week_start": None if values.empty else values.idxmax().start_time.isoformat(),
                }
            peaks[scope][label] = peak
    return peaks


def _save_results(directory, result, steps, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    performance = result.replay.weekly
    cohorts = performance[["cohort_sha256", "evaluation_visitors_sha256", "evaluation_targets_sha256",
                           "evaluation_history_sha256"]].rename(columns={"cohort_sha256": "evaluation_cohort_sha256"})
    tables = {
        "weekly-input-monitoring.csv": result.weekly_drift,
        "weekly-performance.csv": performance,
        "weekly-combined.csv": result.combined,
        "weekly-replay-summary.csv": result.replay.summary,
        "weekly-fitting-metadata.csv": result.replay.fits,
        "weekly-evaluation-fingerprints.csv": cohorts,
        "metric-step-calendar.csv": steps,
    }
    paths = []
    for name, table in tables.items():
        path = directory / name
        table.replace([np.inf, -np.inf], np.nan).to_csv(path, float_format="%.17g")
        paths.append(path)
    for extension in ("png", "pdf"):
        path = directory / f"weekly-monitoring.{extension}"
        result.figure.savefig(path, dpi=300)
        paths.append(path)
    path = directory / "investigation-metadata.json"
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return [*paths, path]


def run_weekly_investigation(cfg, *, output_dir=None, require_clean=True):
    """Load data, verify the holdout, and run and record a single investigation."""
    with investigation_run(cfg, RUN_NAME, require_clean=require_clean) as run:
        ev, _ = load_events(cfg)
        props, _ = load_properties(cfg)
        tree = load_category_tree(cfg)
        ev = ev.loc[ev.ts < cfg["DATA_END"], REPLAY_EVENT_COLUMNS]
        historical = ev.ts < cfg["TEST_START"]
        holdout = make_window(ev.loc[historical], ev.loc[~historical], "production holdout")
        holdout_sha256 = verify_holdout(holdout, cfg["HOLDOUT_SHA256"])
        del holdout

        _, roots = category_lookups(tree)
        drift = weekly_input_monitoring(ev, props=props, root_of=roots, cfg=cfg)
        replay = weekly_performance_replay(ev, props=props, tree=tree, cfg=cfg)
        combined = align_weekly_results(
            drift, replay.weekly, freeze_date=cfg["FREEZE_DATE"], data_end=cfg["DATA_END"],
        )
        steps = metric_step_mapping(drift.index, replay.weekly.index)
        params = _configuration(replay, cfg)
        fingerprints = {
            "production_holdout_sha256": holdout_sha256,
            "events_sha256": frame_sha256(ev),
            "properties_sha256": frame_sha256(props),
            "category_tree_sha256": frame_sha256(tree),
        }
        run_id = None if run is None else run.info.run_id
        lineage = git_lineage() if run is None else {key: run.data.tags[key] for key in ("git_commit", "git_dirty")}
        peaks = _psi_peaks(drift, combined)
        metadata = {
            "configuration": params,
            "git": lineage,
            "mlflow_run_id": run_id,
            "fingerprints": fingerprints,
            "fingerprint_scope": {
                "events": {"columns": REPLAY_EVENT_COLUMNS, "rows": "cleaned events strictly before DATA_END"},
                "properties": {
                    "columns": props.columns.tolist(),
                    "rows": "All supplied cleaned snapshots, no temporal filter; re-filings use whole observed weeks",
                    "properties": sorted(props.prop.unique().tolist()),
                    "first_snapshot": props.ts.min().isoformat(),
                    "last_snapshot": props.ts.max().isoformat(),
                },
                "category_tree": {"columns": tree.columns.tolist(), "rows": "entire dataset taxonomy"},
                "production_holdout": {
                    "rows": "scored seed and target visitor-item pairs in TEST_START <= ts < DATA_END",
                    "expected_sha256": cfg["HOLDOUT_SHA256"],
                    "verified": True,
                },
                "weekly_cohort": {
                    "rows": "scored seeds and targets per replay window (holdout protocol)",
                    "visitors_columns": ["visitor", "seed", "returning", "seed_cold"],
                    "targets_columns": ["visitor", "itemid", "cart", "cold"],
                    "history_columns": ["visitor", "itemid"],
                    "history_rows": "distinct pre-week interactions of scored visitors",
                },
                "weekly_fit": {"columns": REPLAY_EVENT_COLUMNS, "rows": "events strictly before each fit cutoff"},
                "serialization": "Existing frame_sha256 and holdout_fingerprint protocols",
            },
            "psi_peaks": peaks,
            "library_versions": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "pyarrow", "networkx", "threadpoolctl", "matplotlib", "mlflow-skinny",
            )},
        }
        figure = combined_monitoring_figure(combined, cfg=cfg)
        result = WeeklyInvestigation(drift, replay, combined, figure, run_id, holdout_sha256)

        output = TemporaryDirectory(prefix="recs-task5-") if output_dir is None else nullcontext(output_dir)
        with output as directory:
            paths = _save_results(Path(directory), result, steps, metadata)
            if run is not None:
                import mlflow

                log_investigation_result(
                    params=params,
                    metrics={
                        "summary": _numeric_rows(replay.summary),
                        "psi_maximum": {
                            scope: {label: {col: value["maximum"] for col, value in columns.items()}
                                    for label, columns in groups.items()}
                            for scope, groups in peaks.items()
                        },
                        "duration": {"replay_seconds": replay.elapsed_seconds},
                    },
                    fingerprints=fingerprints,
                    weekly_metrics=_weekly_metrics(steps, drift, replay),
                )
                for path in paths:
                    mlflow.log_artifact(str(path))
        return result
