import joblib
import numpy as np
import pandas as pd
import pytest

from recs import replay
from recs.category import category_lookups
from recs.evaluation import evaluate
from recs.models.knn import fit_knn
from recs.models.popularity import popularity
from recs.monitoring import WEEK_FREQ, weekly_input_monitoring
from recs.recommend import cf_plus_category
from recs.window import holdout_fingerprint, make_window, verify_holdout


def week(date):
    return pd.Period(date, freq=WEEK_FREQ)


@pytest.fixture
def dataset():
    events = pd.DataFrame([
        ("2015-07-04", 1, 0, 10),
        ("2015-07-05", 1, 0, 11),
        ("2015-07-05", 9, 0, 12),  # Popularity-only item at freeze
        ("2015-07-06", 2, 0, 20),  # Exactly at freeze, cold seed
        ("2015-07-07", 2, 0, 10),
        ("2015-07-07", 2, 0, 12),
        ("2015-07-08", 2, 0, 21),
        ("2015-07-08", 4, 0, 11),
        ("2015-07-09", 4, 0, 21),
        ("2015-07-13", 4, 0, 31),  # Exactly at refit cutoff, cold seed
        ("2015-07-14", 4, 1, 20),  # Known only to the refit
        ("2015-07-15", 4, 0, 22),  # Unknown to both
        ("2015-07-16", 4, 0, 11),  # History and therefore excluded
        ("2015-07-27", 5, 0, 41),  # Observed week without any eligible targets
        ("2015-07-27 12:00", 5, 0, 42),  # Exactly at DATA_END, excluded
        ("2015-07-28", 5, 0, 43),  # After DATA_END, also excluded
    ], columns=["ts", "visitor", "ev", "itemid"]).assign(ts=lambda df: pd.to_datetime(df.ts, format="mixed"))
    props = pd.DataFrame([
        ("2015-07-01", 10, "categoryid", 100),
        ("2015-07-01", 11, "categoryid", 100),
        ("2015-07-01", 12, "categoryid", 100),
        ("2015-07-01", 20, "categoryid", 100),
        ("2015-07-01", 21, "categoryid", 101),
        ("2015-07-06", 31, "categoryid", 100),  # Snapshot at freeze is permitted
        ("2015-07-13", 20, "categoryid", 101),
        ("2015-07-13", 31, "categoryid", 101),
        ("2015-07-14", 31, "categoryid", 102),  # Future snapshot for the 13 July fit
    ], columns=["ts", "itemid", "prop", "value"]).assign(ts=lambda df: pd.to_datetime(df.ts))
    tree = pd.DataFrame({"categoryid": [1, 100, 101, 102], "parentid": [None, 1, 1, 1]})
    cfg = {
        "FREEZE_DATE": pd.Timestamp("2015-07-06"),
        "DATA_END": pd.Timestamp("2015-07-27 12:00"),
        "TRAIN_START": pd.Timestamp("2015-07-05"),
        "TEST_START": pd.Timestamp("2015-07-13"),
        "N_SLOTS": 20,
        "EVENT_WEIGHT": np.array([1., 2., 3.]),
        "MAX_ITEMS_PER_VISITOR": 200,
        "KNN_NEIGHBOURS": 100,
        "SEED": 3217,
        "N_JOBS": 1,
    }
    return events, props, tree, cfg


def test_replay_preserves_fitted_state_and_reuses_the_weekly_request_context(dataset, monkeypatch):
    ev, props, tree, cfg = dataset
    windows, scores, category_fits = [], [], []
    original_score = replay._score_models
    original_category_tops = replay.category_tops

    def capture_fit(w, cutoff, **kwargs):
        pd.testing.assert_frame_equal(w.tr, ev.loc[ev.ts < cutoff])
        assert w.tr.ts.max() < cutoff
        windows.append(w)
        return original_fit(w, cutoff, **kwargs)

    def capture_score(w, state, **kwargs):
        scores.append((w, state, joblib.hash(state)))
        return original_score(w, state, **kwargs)

    def capture_category_fit(w, cutoff, snapshot_at, **kwargs):
        assert snapshot_at == cutoff
        assert kwargs["pop_days"] == 14
        category_fits.append((w, cutoff))
        return original_category_tops(w, cutoff, snapshot_at, **kwargs)

    original_fit = replay._fit_models
    monkeypatch.setattr(replay, "_fit_models", capture_fit)
    monkeypatch.setattr(replay, "_score_models", capture_score)
    monkeypatch.setattr(replay, "category_tops", capture_category_fit)
    result = replay.weekly_performance_replay(ev, props=props, tree=tree, cfg=cfg)

    assert len(windows) == len(result.fits) == 4
    assert [cutoff for _, cutoff in category_fits] == result.fits.fit_cutoff.tolist()
    assert all(fitted_window is w for (fitted_window, _), w in zip(category_fits, windows))
    first_window, frozen, frozen_hash = scores[0]
    assert first_window is windows[0]
    second_window, fresh, _ = scores[1]
    assert second_window is windows[1] and scores[2][0] is second_window
    assert scores[2][1] is frozen and fresh is not frozen
    assert all(state is frozen and digest == frozen_hash for _, state, digest in scores[2::2])
    assert joblib.hash(frozen) == frozen_hash
    assert second_window.vis.seed.tolist() == [31]
    assert second_window.vis.seed_cold.tolist() == [True]
    assert second_window.hist.itemid.tolist() == [11, 21]
    assert second_window.tg.itemid.tolist() == [20, 22]
    assert second_window.tg.cold.tolist() == [False, True]

    assert frozen.categories.loc[31] == 100
    assert fresh.categories.loc[31] == 101
    assert frozen.serve_kwargs["top_leaf"][100] == [10, 11, 12]
    assert fresh.serve_kwargs["top_leaf"][101] == [21, 20]
    assert frozen.serve_kwargs["pop_list"] == [10, 11, 12]
    assert 20 in fresh.serve_kwargs["pop_list"]
    assert frozen.serve_kwargs["pos"].index.tolist() == [10, 11]
    assert 20 in fresh.serve_kwargs["pos"].index

    first, second = result.weekly.iloc[:2].itertuples()
    assert first.frozen_known_target_share == first.refit_known_target_share == pytest.approx(1 / 4)  # Item 21 is a target for two visitors.
    assert second.frozen_known_target_count == second.frozen_known_target_share == 0
    assert second.refit_known_target_count == 1
    assert second.refit_known_target_share == 0.5
    assert second.frozen_hybrid_parity_visitors == second.refit_hybrid_parity_visitors == 1
    assert second.cohort_sha256 == holdout_fingerprint(second_window)
    assert result.fits.used_by_frozen.tolist() == [True, False, False, False]


def test_replay_aligns_with_drift_and_reports_partial_and_empty_weeks(dataset):
    ev, props, tree, cfg = dataset
    result = replay.weekly_performance_replay(ev, props=props, tree=tree, cfg=cfg)
    _, roots = category_lookups(tree)
    drift = weekly_input_monitoring(ev[ev.ts < cfg["DATA_END"]], props=props, root_of=roots, cfg=cfg)
    weekly = result.weekly
    assert weekly.index.equals(pd.period_range("2015-07-06", periods=4, freq=WEEK_FREQ, name="week"))
    aligned = weekly.loc[weekly.index.intersection(drift.index)]
    pd.testing.assert_series_equal(aligned.evaluation_events.rename("events"), drift.events.loc[aligned.index])
    pd.testing.assert_series_equal(aligned.incomplete_boundary_week, drift.incomplete_boundary_week.loc[aligned.index])

    empty, partial = weekly.iloc[2:].itertuples()
    assert empty.evaluation_events == empty.evaluated_visitors == empty.evaluation_targets == 0
    assert np.isnan(empty.frozen_knn_recall_at_20)
    assert np.isnan(empty.refit_hybrid_ndcg_at_20)
    assert np.isnan(empty.frozen_known_target_share)
    assert partial.incomplete_boundary_week
    assert partial.evaluation_end_exclusive == cfg["DATA_END"]
    assert partial.evaluation_events == 1
    assert partial.evaluated_visitors == 0
    assert result.summary.loc["last_four_weeks", "weeks"] == 4
    assert result.summary.loc["complete_weeks", "weeks"] == 3
    assert result.summary.loc["complete_weeks", "weeks_with_targets"] == 2

    metric = "frozen_knn_recall_at_20"
    first, second = weekly.iloc[:2].itertuples()
    assert result.summary.loc["last_four_weeks", metric] == (
        first.frozen_knn_recall_at_20 + second.frozen_knn_recall_at_20
    ) / 2
    assert second.frozen_knn_recall_at_20_change == second.frozen_knn_recall_at_20 - first.frozen_knn_recall_at_20
    assert second.frozen_knn_recall_at_20_relative_change == pytest.approx(
        second.frozen_knn_recall_at_20 / first.frozen_knn_recall_at_20 - 1
    )
    assert second.refit_minus_frozen_knn_recall_at_20 == second.refit_knn_recall_at_20 - second.frozen_knn_recall_at_20


def test_replay_handles_empty_log_and_exclusive_monday_end(dataset):
    ev, props, tree, cfg = dataset
    cfg = {**cfg, "DATA_END": pd.Timestamp("2015-07-13")}
    result = replay.weekly_performance_replay(ev.iloc[:0], props=props, tree=tree, cfg=cfg)
    assert result.weekly.index.tolist() == [week("2015-07-06")]
    assert result.weekly.incomplete_boundary_week.all()
    assert result.weekly.evaluation_targets.eq(0).all()
    assert result.fits.fit_events.eq(0).all()
    assert result.summary.loc["complete_weeks", "weeks"] == 0
    assert np.isnan(result.summary.loc["complete_weeks", "refit_hybrid_recall_at_20"])


def test_replay_preserves_production_path_and_holdout(dataset):
    ev, props, tree, cfg = dataset
    before = ev.copy(deep=True)
    props_before = props.copy(deep=True)
    cutoff = cfg["TEST_START"]
    parent, _ = category_lookups(tree)

    def production_scores():
        evaluation = ev[(ev.ts >= cutoff) & (ev.ts < cfg["DATA_END"])]
        w = make_window(ev[ev.ts < cutoff], evaluation, "holdout")
        fit = w.tr[w.tr.ts >= cfg["TRAIN_START"]]
        knn = fit_knn(fit, cfg=cfg)
        pop = popularity(fit, cutoff, 14, cfg=cfg)
        recs, _, _ = cf_plus_category(
            w, knn, pop, cutoff, cutoff, props=props, parent=parent, pop_days=14, w_hist=0.25,
            fit_events=fit, cfg=cfg,
        )
        return w, evaluate(w, recs, cfg=cfg)[0], recs

    holdout, expected_metrics, expected_recs = production_scores()
    expected_hash = holdout_fingerprint(holdout)
    replay.weekly_performance_replay(ev, props=props, tree=tree, cfg=cfg)
    actual_holdout, actual_metrics, actual_recs = production_scores()
    verify_holdout(actual_holdout, expected_hash)
    pd.testing.assert_series_equal(pd.Series(actual_metrics), pd.Series(expected_metrics))
    pd.testing.assert_frame_equal(actual_recs, expected_recs)
    pd.testing.assert_frame_equal(ev, before)
    pd.testing.assert_frame_equal(props, props_before)
