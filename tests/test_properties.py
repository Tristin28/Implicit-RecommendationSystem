import pandas as pd
from recs.properties import at_event_time
from recs.properties import asof

def test_at_event_time_handles_property_changes():
    # ARRANGE: Create synthetic property snapshots
    props = pd.DataFrame({
        "ts": pd.to_datetime([
            "2015-08-01", "2015-08-01",
            "2015-08-10", "2015-08-10"
        ]),
        "itemid": [123, 123, 123, 123],
        "prop": [
            "categoryid", "available",
            "categoryid", "available"
        ],
        "value": [10, 1, 20, 0]
    })

    # Two interactions with the same product
    ev = pd.DataFrame({
        "ts": pd.to_datetime([
            "2015-08-05",
            "2015-08-12"
        ]),
        "itemid": [123, 123]
    })

    # ACT: Retrieve properties at each event's date
    categories = at_event_time("categoryid", props=props, ev=ev)
    availability = at_event_time("available", props=props, ev=ev)

    # ASSERT: The first event must not use future properties
    assert categories[0] == 10
    assert availability[0] == 1

    # ASSERT: The second event must use the updated properties
    assert categories[1] == 20
    assert availability[1] == 0


def test_asof_does_not_use_future_snapshots():
    # ARRANGE: Product 123 changes category over time.
    props = pd.DataFrame({
        "ts": pd.to_datetime([
            "2015-08-01",
            "2015-09-10"
        ]),
        "itemid": [123, 123],
        "prop": ["categoryid", "categoryid"],
        "value": [10, 20]
    })

    cutoff = pd.Timestamp("2015-09-04")

    # ACT: Retrieve the latest category known by the cutoff.
    result = asof("categoryid", cutoff, props=props)

    # ASSERT: The future category must not be used.
    assert result.loc[123] == 10


def test_at_event_time_handles_missing_categories():
    # ARRANGE: Create synthetic property data.
    # Product 123 receives category 10 on 10 August.
    # Product 999 has no recorded category.
    props = pd.DataFrame({
        "ts": pd.to_datetime(["2015-08-10"]),
        "itemid": [123],
        "prop": ["categoryid"],
        "value": [10]
    })

    # Create three events to test different situations.
    ev = pd.DataFrame({
        "ts": pd.to_datetime([
            "2015-08-05",
            "2015-08-08",
            "2015-08-12"
        ]),
        "itemid": [123, 999, 123]
    })

    # ACT: Retrieve categories at each event timestamp.
    result = at_event_time(
        "categoryid", props=props, ev=ev
    )

    # ASSERT: Verify correct handling of missing categories.
    assert result[0] == -1  # Category not recorded yet
    assert result[1] == -1  # Product never categorised
    assert result[2] == 10  # Category is now known