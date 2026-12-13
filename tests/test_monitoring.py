import numpy as np
import pandas as pd
import pytest

from recs.category import category_lookups
from recs.monitoring import psi_by_week, weekly_input_monitoring


CFG = {"FREEZE_DATE": pd.Timestamp("2015-07-06")}
REFERENCE_MONDAYS = ("2015-06-08", "2015-06-15", "2015-06-22", "2015-06-29")


def period(date):
    return pd.Period(date, freq="W-SUN")


def psi_for_rows(rows):
    dates, roots, views = zip(*rows)
    return psi_by_week(roots, views=views, wk=pd.PeriodIndex(dates, freq="W-SUN"), cfg=CFG)


def test_identical_distributions_have_zero_psi():
    rows = [(day, root, True) for day in (*REFERENCE_MONDAYS, "2015-07-06") for root in (1, 2)]
    assert (psi_for_rows(rows) == 0).all()


def test_psi_averages_only_reference_weeks_equally_and_uses_views():
    rows = [
        ("2015-06-07", 3, True),  # Sunday before the reference
        ("2015-06-08", 2, True),
        ("2015-06-15", 1, True),
        ("2015-06-22", 1, True),
        ("2015-07-05", 1, True),  # Sunday in the last reference week
        ("2015-07-05", 2, False),
        ("2015-07-05", -1, True),
        ("2015-07-06", 2, True),  # Monday after the reference
    ] + [("2015-06-08", 2, True)] * 8
    scores = psi_for_rows(rows)

    # One reference week is entirely root 2 and the other three are root 1.
    # At freeze, root 1 is absent from the observed mix.
    expected = -0.75 * np.log(1e-6 / (0.75 + 1e-6)) + 0.75 * np.log((1 + 1e-6) / (0.25 + 1e-6))
    assert scores.loc[period("2015-07-06")] == pytest.approx(expected)
    # Root 3 appears before the reference but is absent from the reference mix.
    assert scores.loc[period("2015-06-07")] > 0
    assert scores.index.name == "week"


@pytest.mark.parametrize("reference_size", [0, 3])
def test_psi_is_undefined_with_missing_reference_weeks(reference_size):
    rows = [(day, 1, True) for day in REFERENCE_MONDAYS[:reference_size]]
    rows += [(day, -1, True) for day in REFERENCE_MONDAYS[reference_size:]]
    rows.append(("2015-07-06", 1, True))
    assert psi_for_rows(rows).isna().all()


def test_psi_is_empty_without_any_known_views():
    assert psi_for_rows([("2015-06-08", -1, True), ("2015-07-06", 1, False)]).empty


@pytest.fixture
def catalogue():
    props = pd.DataFrame([
        ("2015-06-07", 1, "categoryid", 10),
        ("2015-07-06", 2, "categoryid", 11),  # Exactly at freeze, same root as 10
        ("2015-07-08", 1, "available", 1),
        ("2015-07-09", 1, "categoryid", 20),
        ("2015-07-10", 3, "categoryid", 99),  # Absent from the taxonomy
        ("2015-07-11", 5, "categoryid", 10),  # First listed after freeze
        ("2015-07-12", 1, "categoryid", 21),  # Re-filing within the same root
        ("2015-07-13 12:00", 4, "categoryid", 20),
    ], columns=["ts", "itemid", "prop", "value"]).assign(ts=lambda df: pd.to_datetime(df.ts, format="mixed"))
    tree = pd.DataFrame({
        "categoryid": [1, 2, 10, 11, 20, 21],
        "parentid": [None, None, 1, 1, 2, 2],
    })
    _, root_of = category_lookups(tree)
    return props, root_of


def test_weekly_replay_aggregates_and_uses_point_in_time_categories(catalogue):
    props, root_of = catalogue
    events = pd.DataFrame([
        ("2015-06-07 12:00", 1, 1),
        *((day, 1, 0) for day in REFERENCE_MONDAYS),
        ("2015-07-06", 2, 0),
        ("2015-07-07", 1, 0),
        ("2015-07-09", 1, 0),  # Snapshot at the event timestamp is eligible
        ("2015-07-10", 3, 0),
        ("2015-07-11", 2, 1),
        ("2015-07-11", 5, 0),
        ("2015-07-12", 2, 2),
        ("2015-07-13", 4, 0),  # Its only snapshot is later that day
    ], columns=["ts", "itemid", "ev"], index=range(10, 23)).assign(
        ts=lambda df: pd.to_datetime(df.ts, format="mixed"),
    )
    weekly = weekly_input_monitoring(events, props=props, root_of=root_of, cfg=CFG)
    assert weekly.index.equals(pd.period_range("2015-06-07", "2015-07-13", freq="W-SUN", name="week"))

    current = weekly.loc[period("2015-07-06")]
    assert current.events == 7
    assert current.views == 5
    assert current.carts == 1
    assert current.view_to_cart_ratio == 1 / 5
    assert current.new_item_share == 5 / 7  # Three events for item 2 and one each for items 3 and 5
    assert current.category_refilings == 2  # Two records for item 1, including a within-root change
    assert current.event_view_coverage == 4 / 5
    assert current.frozen_view_coverage == 3 / 5
    assert current.psi_frozen == 0
    # As-of-event, exactly one of four known views moves from root 1 to root 2.
    expected = (np.log((1 + 1e-6) / (3 / 4 + 1e-6)) + np.log((1 / 4 + 1e-6) / 1e-6)) / 4
    assert current.psi_event == pytest.approx(expected)

    first, last = weekly.iloc[0], weekly.iloc[-1]
    assert weekly.index[weekly.incomplete_boundary_week].tolist() == [weekly.index[0], weekly.index[-1]]
    assert first.views == 0
    assert first.new_item_share == 1
    assert pd.isna(first.view_to_cart_ratio)
    assert pd.isna(first.event_view_coverage)
    assert last.event_view_coverage == last.frozen_view_coverage == 0
    assert pd.isna(last.psi_event) and pd.isna(last.psi_frozen)


def test_weekly_replay_empty_events(catalogue):
    props, root_of = catalogue
    ev = pd.DataFrame({"ts": pd.Series(dtype=props.ts.dtype), "itemid": pd.Series(dtype="int64"),
                       "ev": pd.Series(dtype="int8")})
    weekly = weekly_input_monitoring(ev, props=props, root_of=root_of, cfg=CFG)
    assert weekly.empty
    assert weekly.index.freqstr == "W-SUN"
    assert weekly.index.name == "week"
