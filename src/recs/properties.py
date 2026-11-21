"""Time-aware property selection from Section 1, cell 6.

Pass the time-sorted property/event frames produced by the notebook loaders.
latest() is retained only for the original snapshot_at=None trap branches.
"""

import numpy as np
import pandas as pd


def asof(prop: str, at, *, props) -> pd.Series:
    '''Item → value in the latest weekly snapshot at or before `at`.'''
    p = props[(props.prop == prop) & (props.ts <= at)]
    return p.groupby("itemid").value.last()             # props is sorted by time


def latest(prop: str, *, props) -> pd.Series:
    '''⚠ Item → value in the last snapshot of the file, whatever the date of the event. Trap 1 only.'''
    return props[props.prop == prop].groupby("itemid").value.last()


def at_event_time(prop: str, *, props, ev) -> np.ndarray:
    '''For every event, the item's value in the latest snapshot at or before the event (-1 = no snapshot yet).'''
    p = props.loc[props.prop == prop, ["ts", "itemid", "value"]]
    m = pd.merge_asof(ev[["ts", "itemid"]], p, on="ts", by="itemid", direction="backward")
    return m.value.fillna(-1).astype(np.int32).values


def listed_items(props):
    """First category snapshot per item, exactly the cell 6 `listed` calculation."""
    return props[props.prop == "categoryid"].groupby("itemid").ts.min()
