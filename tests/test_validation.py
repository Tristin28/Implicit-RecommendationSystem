import pandas as pd
import pandera.pandas as pa
import pytest

from recs.validate import (
    EVENT_SCHEMA,
    PROPERTY_SCHEMA,
    CATEGORY_SCHEMA,
    validate_frame,
    check_split,
)

@pytest.fixture
def temporal_split(events):
    start = pd.Timestamp("2015-09-03")
    end = pd.Timestamp("2015-09-18")

    train = events[events.ts < start].copy()

    holdout = events[
        (events.ts >= start) & (events.ts < end)
    ].copy()

    return train, holdout, start, end

@pytest.fixture
def events():
    return pd.DataFrame({
        "ts": pd.to_datetime([
            "2015-09-01",
            "2015-09-02",
            "2015-09-03",
        ]),
        "visitor": pd.Series([1, 1, 2], dtype="int32"),
        "ev": pd.Series([0, 1, 2], dtype="int8"),
        "itemid": pd.Series([100, 200, 300], dtype="int32"),
        "order_id": pd.Series(
            [None, None, 10], dtype="Int32"
        ),
    })


@pytest.fixture
def properties():
    return pd.DataFrame({
        "ts": pd.to_datetime([
            "2015-09-01",
            "2015-09-02",
        ]),
        "itemid": pd.Series([100, 100], dtype="int32"),
        "prop": pd.Series(
            ["categoryid", "available"], dtype="category"
        ),
        "value": pd.Series([20, 1], dtype="int32"),
    })


@pytest.fixture
def categories():
    return pd.DataFrame({
        "categoryid": pd.Series([10, 20], dtype="int32"),
        "parentid": pd.Series([None, 10], dtype="float64"),
    })


def test_valid_events(events):
    result = validate_frame(events, EVENT_SCHEMA)

    pd.testing.assert_frame_equal(result, events)


def test_negative_itemid(events):
    events.loc[0, "itemid"] = -1

    with pytest.raises(pa.errors.SchemaErrors):
        validate_frame(events, EVENT_SCHEMA)


def test_itemid_exceeds_key_capacity(events):
    events.loc[0, "itemid"] = 2**20

    with pytest.raises(pa.errors.SchemaErrors):
        validate_frame(events, EVENT_SCHEMA)


def test_invalid_event_type(events):
    events.loc[0, "ev"] = 3

    with pytest.raises(pa.errors.SchemaErrors):
        validate_frame(events, EVENT_SCHEMA)


def test_invalid_timestamp(events):
    events["ts"] = ["invalid", "invalid", "invalid"]

    with pytest.raises(pa.errors.SchemaErrors):
        validate_frame(events, EVENT_SCHEMA)


def test_unexpected_column(events):
    events["unexpected"] = 1

    with pytest.raises(pa.errors.SchemaErrors):
        validate_frame(events, EVENT_SCHEMA)


def test_duplicate_event(events):
    events = pd.concat(
        [events, events.iloc[[2]]],
        ignore_index=True,
    )

    with pytest.raises(pa.errors.SchemaErrors):
        validate_frame(events, EVENT_SCHEMA)


def test_missing_order_id_allowed(events):
    events.loc[0, "order_id"] = pd.NA

    result = validate_frame(events, EVENT_SCHEMA)

    assert pd.isna(result.loc[0, "order_id"])

def test_valid_properties(properties):
    result = validate_frame(properties, PROPERTY_SCHEMA)

    pd.testing.assert_frame_equal(result, properties)


def test_invalid_availability(properties):
    properties.loc[1, "value"] = 2

    with pytest.raises(pa.errors.SchemaErrors):
        validate_frame(properties, PROPERTY_SCHEMA)


def test_valid_categories(categories):
    result = validate_frame(categories, CATEGORY_SCHEMA)

    pd.testing.assert_frame_equal(result, categories)


def test_missing_parent_allowed(categories):
    result = validate_frame(categories, CATEGORY_SCHEMA)

    assert pd.isna(result.loc[0, "parentid"])


def test_duplicate_category(categories):
    categories.loc[1, "categoryid"] = 10

    with pytest.raises(pa.errors.SchemaErrors):
        validate_frame(categories, CATEGORY_SCHEMA)

def test_valid_temporal_split(temporal_split):
    train, holdout, start, end = temporal_split

    problems = check_split(train, holdout, start, end)

    assert problems == []


def test_future_event_in_training(temporal_split):
    train, holdout, start, end = temporal_split

    train.loc[0, "ts"] = start + pd.Timedelta(days=1)

    problems = check_split(train, holdout, start, end)

    assert any(
        "training events occur on or after" in problem
        for problem in problems
    )


def test_early_event_in_holdout(temporal_split):
    train, holdout, start, end = temporal_split

    holdout["ts"] = start - pd.Timedelta(days=1)

    problems = check_split(train, holdout, start, end)

    assert any(
        "holdout events occur before" in problem
        for problem in problems
    )


def test_late_event_in_holdout(temporal_split):
    train, holdout, start, end = temporal_split

    holdout["ts"] = end

    problems = check_split(train, holdout, start, end)

    assert any(
        "holdout events occur on or after" in problem
        for problem in problems
    )


def test_overlapping_events(temporal_split):
    train, holdout, start, end = temporal_split

    train = pd.concat(
        [train, holdout],
        ignore_index=True,
    )

    problems = check_split(train, holdout, start, end)

    assert any(
        "events appear in both datasets" in problem
        for problem in problems
    )


def test_empty_training_data(temporal_split):
    train, holdout, start, end = temporal_split

    train = train.iloc[0:0]

    problems = check_split(train, holdout, start, end)

    assert "Training data is empty." in problems


def test_empty_holdout_data(temporal_split):
    train, holdout, start, end = temporal_split

    holdout = holdout.iloc[0:0]

    problems = check_split(train, holdout, start, end)

    assert "Holdout data is empty." in problems