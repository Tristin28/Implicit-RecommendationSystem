import csv
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from recs import tracking
from recs import weekly_investigation as investigation
from recs.config import load_config
from recs.data import frame_sha256
from recs.monitoring import WEEK_FREQ
from recs.window import HoldoutChangedError, holdout_fingerprint, make_window

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


@pytest.fixture
def weekly_tables():
    weeks = pd.period_range("2015-07-06", periods=3, freq=WEEK_FREQ, name="week")
    performance = pd.DataFrame({
        "evaluation_events": [2, 0, 1],
        "incomplete_boundary_week": [False, False, True],
    }, index=weeks)
    drift = pd.DataFrame({
        "events": [3, 2, 1],
        "psi_event": [0.1, 0.2, np.nan],
        "incomplete_boundary_week": [False, False, True],
    }, index=pd.PeriodIndex([weeks[0] - 1, weeks[0], weeks[2]], name="week"))
    return drift, performance


def align(drift, performance):
    return investigation.align_weekly_results(
        drift, performance, freeze_date=pd.Timestamp("2015-07-06"), data_end=pd.Timestamp("2015-07-22"),
    )


def test_alignment_retains_reference_separately_and_preserves_a_replay_gap(weekly_tables):
    drift, performance = weekly_tables
    combined = align(drift, performance)
    pd.testing.assert_index_equal(combined.index, performance.index)
    assert combined.monitoring_available.tolist() == [True, False, True]
    assert combined.incomplete_boundary_week.tolist() == [False, False, True]
    assert combined.psi_event.iloc[0] == 0.2
    assert combined.psi_event.iloc[1:].isna().all()
    assert pd.isna(combined.events.iloc[1])
    assert combined.evaluation_events.iloc[1] == 0
    assert drift.psi_event.tolist()[:2] == [0.1, 0.2]


@pytest.mark.parametrize("table", [0, 1])
@pytest.mark.parametrize("invalid", ["duplicated", "unordered", "wrong_frequency"])
def test_alignment_rejects_invalid_weekly_indices(weekly_tables, table, invalid):
    tables = list(weekly_tables)
    frame = tables[table]
    if invalid == "duplicated":
        tables[table] = pd.concat([frame.iloc[:1], frame])
    elif invalid == "unordered":
        tables[table] = frame.iloc[::-1]
    else:
        tables[table] = frame.set_axis(frame.index.asfreq("W-MON"))
    with pytest.raises(ValueError, match="unique|W-SUN"):
        align(*tables)


def test_alignment_rejects_missing_or_inconsistent_weeks(weekly_tables):
    drift, performance = weekly_tables
    with pytest.raises(ValueError, match="entire configured replay calendar"):
        align(drift, performance.drop(performance.index[1]))
    with pytest.raises(ValueError, match="Missing monitoring"):
        align(drift.iloc[:2], performance)
    with pytest.raises(ValueError, match="counts disagree"):
        align(drift.assign(events=[3, 2, 0]), performance)
    with pytest.raises(ValueError, match="flags disagree"):
        align(drift.assign(incomplete_boundary_week=False), performance)
    with pytest.raises(ValueError, match="boolean incomplete"):
        align(drift.assign(incomplete_boundary_week=pd.NA), performance)
    with pytest.raises(ValueError, match="beyond the configured replay"):
        align(pd.concat([drift, drift.iloc[[-1]].set_axis(drift.index[[-1]] + 1)]), performance)


def test_metric_steps_use_calendar_weeks_and_preserve_unobserved_periods(weekly_tables):
    drift, performance = weekly_tables
    # Leave an unobserved calendar week between monitoring and replay.
    weeks = pd.PeriodIndex([drift.index[0] - 1, *drift.index[1:]], name="week")
    steps = investigation.metric_step_mapping(weeks, performance.index)
    assert steps.step.tolist() == [0, 1, 2, 3, 4]
    assert steps.week_start.dt.strftime("%Y-%m-%d").tolist() == [
        "2015-06-22", "2015-06-29", "2015-07-06", "2015-07-13", "2015-07-20",
    ]
    assert steps.has_monitoring.tolist() == [True, False, True, False, True]
    assert steps.has_replay.tolist() == [False, False, True, True, True]
    assert (steps.week_end_exclusive - steps.week_start).eq(pd.Timedelta(days=7)).all()


@pytest.fixture
def inputs(monkeypatch):
    cfg = load_config(CONFIG_PATH)
    cfg.update({
        "MLFLOW_TRACKING_URI": "none",
        "TEST_START": pd.Timestamp("2015-07-20"),
        "DATA_END": pd.Timestamp("2015-07-23"),
        "PSEUDONYM_KEY": b"private-test-key",
    })
    reference_dates = pd.date_range("2015-06-08", periods=4, freq="7D")
    ev = pd.DataFrame([
        *[(day, 1, 0, 10) for day in reference_dates],
        (pd.Timestamp("2015-06-30"), 1, 0, 11),
        (pd.Timestamp("2015-07-06"), 2, 0, 20),
        (pd.Timestamp("2015-07-07"), 2, 0, 10),
        (pd.Timestamp("2015-07-20"), 3, 0, 10),
        (pd.Timestamp("2015-07-21"), 3, 0, 11),
        (cfg["DATA_END"], 3, 0, 20),
    ], columns=["ts", "visitor", "ev", "itemid"]).assign(order_id=None)
    props = pd.DataFrame({
        "ts": pd.to_datetime(["2015-06-01"] * 3 + ["2015-07-24"]),
        "itemid": [10, 11, 20, 20],
        "prop": ["categoryid"] * 4,
        "value": [100, 100, 101, 100],
    })
    tree = pd.DataFrame({"categoryid": [100, 101], "parentid": [None, None]})
    holdout = make_window(ev[ev.ts < cfg["TEST_START"]], ev[ev.ts.between(
        cfg["TEST_START"], cfg["DATA_END"], inclusive="left",
    )], "test")
    cfg["HOLDOUT_SHA256"] = holdout_fingerprint(holdout)
    monkeypatch.setattr(investigation, "load_events", lambda cfg: (ev, {"key_id": "private-key-id"}))
    monkeypatch.setattr(investigation, "load_properties", lambda cfg: (props, {}))
    monkeypatch.setattr(investigation, "load_category_tree", lambda cfg: tree)
    return cfg, ev, props


@pytest.fixture
def local_tracker(monkeypatch, tmp_path):
    uri = (tmp_path / "mlruns").as_uri()
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "0")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(mlflow.tracking._tracking_service.utils, "_tracking_uri", uri)
    monkeypatch.setattr(mlflow.tracking.fluent, "_active_experiment_id", None)
    return uri, mlflow.MlflowClient(tracking_uri=uri)


@pytest.fixture
def pyplot(monkeypatch, tmp_path):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    return pytest.importorskip("matplotlib.pyplot")


def test_tracking_logs_only_finite_step_values(local_tracker):
    uri, client = local_tracker
    with tracking.investigation_run({"MLFLOW_TRACKING_URI": uri}, "Metric filtering") as run:
        tracking.log_investigation_result(
            params={}, metrics={"summary": {"missing": float("inf")}}, fingerprints={},
            weekly_metrics=[
                (0, {"monitoring": {"psi": 0.0, "coverage": float("nan")}}),
                (1, {"monitoring": {"psi": float("inf"), "coverage": None}}),
                (2, {"monitoring": {"psi": 0.2, "coverage": 0.7}}),
            ],
        )
    run_id = run.info.run_id
    assert [(m.step, m.value) for m in client.get_metric_history(run_id, "monitoring/psi")] == [(0, 0), (2, 0.2)]
    assert [m.step for m in client.get_metric_history(run_id, "monitoring/coverage")] == [2]
    assert json.loads(client.get_run(run_id).data.tags["undefined_metrics"]) == ["summary/missing"]


def test_investigation_runs_once_and_logs_complete_artifacts(inputs, local_tracker, tmp_path, monkeypatch, pyplot):
    cfg, ev, props = inputs
    uri, client = local_tracker
    cfg["MLFLOW_TRACKING_URI"] = uri
    monkeypatch.setattr(tracking, "git_lineage", lambda: {"git_commit": "a" * 40, "git_dirty": "false"})
    replay = investigation.weekly_performance_replay
    replay_run_ids = []

    def capture_replay(*args, **kwargs):
        replay_run_ids.append(mlflow.active_run().info.run_id)
        return replay(*args, **kwargs)

    monkeypatch.setattr(investigation, "weekly_performance_replay", capture_replay)
    result = investigation.run_weekly_investigation(cfg, output_dir=tmp_path / "results")
    pyplot.close(result.figure)
    assert replay_run_ids == [result.run_id]
    assert mlflow.active_run() is None
    run = client.get_run(result.run_id)
    experiment = client.get_experiment_by_name(tracking.INVESTIGATIONS_EXPERIMENT)
    assert [record.info.run_id for record in client.search_runs([experiment.experiment_id])] == [result.run_id]
    assert run.info.run_name == investigation.RUN_NAME
    assert run.info.status == "FINISHED"
    assert run.data.params["psi_smoothing"] == "1e-06"
    assert run.data.params["psi_reference_start"] == "2015-06-08T00:00:00"
    assert run.data.params["popularity_lookback_days"] == "14"
    assert run.data.tags["run_type"] == "investigation"
    assert run.data.tags["git_commit"] == "a" * 40
    assert run.data.tags["git_dirty"] == "false"
    assert run.data.tags["production_holdout_sha256"] == cfg["HOLDOUT_SHA256"]
    assert run.data.tags["properties_sha256"] == frame_sha256(props)
    core_events = ev.loc[ev.ts < cfg["DATA_END"], ["ts", "visitor", "ev", "itemid"]]
    assert run.data.tags["events_sha256"] == frame_sha256(core_events)
    assert [m.step for m in client.get_metric_history(result.run_id, "monitoring/psi_event")] == [0, 1, 2, 3, 4, 6]
    assert [m.step for m in client.get_metric_history(result.run_id, "replay/refit_hybrid_recall_at_20")] == [4, 6]
    assert [m.step for m in client.get_metric_history(result.run_id, "weekly_fit/total_fit_seconds")] == [4, 5, 6]
    assert "summary/last_four_weeks/frozen_hybrid_recall_at_20" in run.data.metrics
    assert "psi_maximum/replay/complete_weeks/psi_event" in run.data.metrics

    paths = {f.path for f in client.list_artifacts(result.run_id)}
    assert paths == {
        "weekly-monitoring.png", "weekly-monitoring.pdf", "weekly-input-monitoring.csv",
        "weekly-performance.csv", "weekly-combined.csv", "weekly-replay-summary.csv",
        "weekly-fitting-metadata.csv", "weekly-evaluation-fingerprints.csv",
        "metric-step-calendar.csv", "investigation-metadata.json",
    }

    def artifact(name):
        return Path(client.download_artifacts(result.run_id, name))

    assert artifact("weekly-monitoring.png").read_bytes().startswith(b"\x89PNG")
    assert artifact("weekly-monitoring.pdf").read_bytes().startswith(b"%PDF")
    metadata_text = artifact("investigation-metadata.json").read_text()
    assert "private-test-key" not in metadata_text
    assert "private-key-id" not in metadata_text
    metadata = json.loads(metadata_text)
    assert metadata["fingerprint_scope"]["production_holdout"]["verified"]
    assert metadata["fingerprint_scope"]["properties"]["last_snapshot"] == "2015-07-24T00:00:00"
    cohorts = pd.read_csv(artifact("weekly-evaluation-fingerprints.csv"))
    assert cohorts.evaluation_cohort_sha256.iloc[0] != cfg["HOLDOUT_SHA256"]
    assert cohorts.evaluation_history_sha256.str.len().eq(64).all()
    fits = pd.read_csv(artifact("weekly-fitting-metadata.csv"))
    assert fits.used_by_frozen.tolist() == [True, False, False]
    assert fits.fit_events_sha256.iloc[0] == frame_sha256(core_events[core_events.ts < cfg["FREEZE_DATE"]])
    assert fits.fit_cutoff.iloc[0] == "2015-07-06"
    steps = pd.read_csv(artifact("metric-step-calendar.csv")).set_index("step")
    assert steps.week_start.loc[4] == "2015-07-06"
    assert not steps.has_monitoring.loc[5] and steps.has_replay.loc[5]
    with artifact("weekly-combined.csv").open(newline="") as file:
        combined = list(csv.DictReader(file))
    assert float(combined[0]["refit_hybrid_recall_at_20"]) == result.combined.refit_hybrid_recall_at_20.iloc[0]
    assert combined[1]["psi_event"] == ""
    assert not client.search_registered_models()

    first, second, third = result.figure.axes
    assert first.get_shared_x_axes().joined(second, third)
    assert all(len(ax.lines) == 2 and len(ax.patches) == 1 for ax in (first, second, third))


def test_disabled_tracking_preserves_holdout_without_mlflow(inputs, monkeypatch, tmp_path, pyplot):
    cfg, _, _ = inputs

    def unexpected(*args, **kwargs):
        pytest.fail("Tracking-disabled execution contacted MLflow")

    monkeypatch.setattr(mlflow, "start_run", unexpected)
    monkeypatch.setattr(mlflow, "set_tracking_uri", unexpected)
    monkeypatch.setattr(investigation, "log_investigation_result", unexpected)
    result = investigation.run_weekly_investigation(cfg, output_dir=tmp_path)
    pyplot.close(result.figure)
    assert result.run_id is None
    assert result.production_holdout_sha256 == cfg["HOLDOUT_SHA256"]
    assert (tmp_path / "weekly-monitoring.pdf").exists()


def test_holdout_mismatch_prevents_replay(inputs, monkeypatch):
    cfg, _, _ = inputs
    cfg["HOLDOUT_SHA256"] = "0" * 64

    def unexpected(*args, **kwargs):
        pytest.fail("Replay ran before verifying the production holdout")

    monkeypatch.setattr(investigation, "weekly_performance_replay", unexpected)
    with pytest.raises(HoldoutChangedError, match="Holdout fingerprint changed"):
        investigation.run_weekly_investigation(cfg)


def test_evidence_run_requires_clean_tree_and_rejects_active_run(inputs, local_tracker, monkeypatch):
    cfg, _, _ = inputs
    cfg["MLFLOW_TRACKING_URI"], client = local_tracker
    monkeypatch.setattr(tracking, "git_lineage", lambda: {"git_commit": "b" * 40, "git_dirty": "true"})
    with pytest.raises(ValueError, match="clean Git working tree"):
        investigation.run_weekly_investigation(cfg)
    assert client.get_experiment_by_name(tracking.INVESTIGATIONS_EXPERIMENT) is None
    with mlflow.start_run(experiment_id="0") as existing:
        with pytest.raises(RuntimeError, match="without an active MLflow run"):
            investigation.run_weekly_investigation(cfg)
        assert mlflow.active_run().info.run_id == existing.info.run_id
