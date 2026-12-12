from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from recs.properties import asof, at_event_time
from recs.category import category_tops


@pytest.fixture
def properties():
    return pd.DataFrame(
        [
            ("2015-05-10", 100, "categoryid", 10),
            ("2015-05-10", 100, "available", 1),
            ("2015-05-10", 200, "categoryid", 30),
            ("2015-05-10", 200, "available", 1),
            ("2015-05-17", 100, "categoryid", 20),
            ("2015-05-17", 100, "available", 0),
            ("2015-05-17", 300, "categoryid", 10),
            ("2015-05-17", 300, "available", 1),
        ],
        columns=["ts", "itemid", "prop", "value"],
    ).assign(ts=lambda df: pd.to_datetime(df["ts"]))

@pytest.mark.parametrize(
    "prop, expected",
    [
        ("categoryid", {100: 10, 200: 30}),
        ("available", {100: 1, 200: 1}),
    ],
)
def test_asof_excludes_future_snapshots(
    properties, prop, expected
):
    cutoff = pd.Timestamp("2015-05-14")

    result = asof(prop, cutoff, props=properties)

    assert result.to_dict() == expected

@pytest.mark.parametrize(
    "prop, expected",
    [
        ("categoryid", {100: 20, 200: 30, 300: 10}),
        ("available", {100: 0, 200: 1, 300: 1}),
    ],
)
def test_asof_includes_snapshot_at_cutoff(
    properties, prop, expected
):
    cutoff = pd.Timestamp("2015-05-17")

    result = asof(prop, cutoff, props=properties)

    assert result.to_dict() == expected

def test_asof_before_first_snapshot(properties):
    cutoff = pd.Timestamp("2015-05-09")

    result = asof("categoryid", cutoff, props=properties)

    assert result.empty

@pytest.mark.parametrize(
    "prop, expected",
    [
        ("categoryid", [-1, 10, 30, -1, 20, 10, -1]),
        ("available", [-1, 1, 1, -1, 0, 1, -1]),
    ],
)
def test_at_event_time(properties, prop, expected):
    events = pd.DataFrame({
        "ts": pd.to_datetime([
            "2015-05-09",
            "2015-05-10",
            "2015-05-14",
            "2015-05-14",
            "2015-05-17",
            "2015-05-17",
            "2015-05-18",
        ]),
        "itemid": [100, 100, 200, 300, 100, 300, 999],
    })

    result = at_event_time(
        prop,
        props=properties,
        ev=events,
    )

    np.testing.assert_array_equal(result, expected)

def test_category_tops_uses_historical_categories(
    properties
):
    cutoff = pd.Timestamp("2015-05-14")

    window = SimpleNamespace(
        tr=pd.DataFrame({
            "ts": pd.to_datetime(["2015-05-12"] * 3),
            "itemid": [100, 200, 300],
            "ev": [0, 0, 0],
        })
    )

    parent = pd.Series({
        10: 1,
        20: 2,
        30: 3,
    })

    tops, cat = category_tops(
        window,
        cutoff,
        cutoff,
        props=properties,
        parent=parent,
        pop_days=14,
        cfg={
            "EVENT_WEIGHT": np.array([1.0, 2.0, 3.0])
        },
    )

    assert cat.to_dict() == {
        100: 10,
        200: 30,
    }

    assert tops["cat"].set_index("itemid")["cat"].to_dict() == {
        100: 10,
        200: 30,
    }

    assert tops["par"].set_index("itemid")["par"].to_dict() == {
        100: 1,
        200: 3,
    }