"""Historical weekly input monitoring from Section 6, cell 26."""

import numpy as np
import pandas as pd

from recs.properties import asof, at_event_time

WEEK_FREQ = "W-SUN"
PSI_REFERENCE_WEEKS = 4
PSI_SMOOTHING = 1e-6


def incomplete_boundary_weeks(weeks, timestamps):
    """Flag weeks extending beyond the observed event-log span."""
    if timestamps.empty:
        return np.ones(len(weeks), dtype=bool)
    return (weeks.start_time < timestamps.min()) | (weeks.end_time > timestamps.max())


def psi_by_week(root, *, views, wk, cfg):
    """Compare known-root view mixes with the mean of four pre-freeze weekly mixes.

    Inputs are aligned by position. Weeks with no known-root views have no mix.
    If any reference week has no mix, PSI is undefined for the entire series.
    """
    freeze_date = cfg["FREEZE_DATE"]
    freeze_week = freeze_date.to_period(WEEK_FREQ)
    if freeze_date != freeze_week.start_time:
        raise ValueError("FREEZE_DATE must be Monday at midnight for a four-week PSI reference.")

    weeks = pd.PeriodIndex(wk, freq=WEEK_FREQ, name="week")
    root = np.asarray(root)
    known_views = np.asarray(views) & (root >= 0)
    if not known_views.any():
        return pd.Series(index=weeks[known_views], dtype=float)

    mix = pd.crosstab(weeks[known_views], root[known_views], rownames=["week"], normalize="index")
    reference_weeks = pd.period_range(
        freeze_week - PSI_REFERENCE_WEEKS, periods=PSI_REFERENCE_WEEKS, freq=WEEK_FREQ,
    )
    if not reference_weeks.isin(mix.index).all():
        return pd.Series(np.nan, index=mix.index)

    reference = mix.loc[reference_weeks].mean()
    return ((mix - reference) * np.log((mix + PSI_SMOOTHING) / (reference + PSI_SMOOTHING))).sum(axis="columns")


def weekly_input_monitoring(ev, *, props, root_of, cfg) -> pd.DataFrame:
    """Replay cell 26 over cleaned, time-sorted events and property snapshots.

    The result has one row per observed event week, indexed by Monday-to-Sunday
    periods. The boundary flag conservatively identifies weeks extending beyond
    the first or last event timestamp. Use all preceding event history for the
    first-seen calculation. The freeze-date mapping on pre-freeze events is
    retrospective and could only be applied once that mapping was available.
    """
    week = ev.ts.dt.to_period(WEEK_FREQ)
    views = ev.ev.eq(0)
    first_seen_week = ev.groupby("itemid").ts.transform("min").dt.to_period(WEEK_FREQ)

    event_category = at_event_time("categoryid", props=props, ev=ev)
    frozen_category = asof("categoryid", cfg["FREEZE_DATE"], props=props)
    event_root = pd.Series(event_category, index=ev.index).map(root_of).fillna(-1).astype(int)
    frozen_root = ev.itemid.map(frozen_category).map(root_of).fillna(-1).astype(int)

    weekly = pd.DataFrame({
        "week": week,
        "view": views,
        "cart": ev.ev.eq(1),
        "new_item": first_seen_week.eq(week),
        "event_known_view": views & event_root.ge(0),
        "frozen_known_view": views & frozen_root.ge(0),
    }).groupby("week").agg(
        events=("view", "size"),
        views=("view", "sum"),
        carts=("cart", "sum"),
        new_item_share=("new_item", "mean"),
        event_known_views=("event_known_view", "sum"),
        frozen_known_views=("frozen_known_view", "sum"),
    )
    view_count = weekly.views.where(weekly.views > 0)
    weekly["view_to_cart_ratio"] = weekly.carts / view_count
    weekly["event_view_coverage"] = weekly.pop("event_known_views") / view_count
    weekly["frozen_view_coverage"] = weekly.pop("frozen_known_views") / view_count

    categories = props.loc[props.prop.eq("categoryid"), ["itemid", "ts", "value"]]
    categories = categories.sort_values(["itemid", "ts"], kind="stable")
    previous = categories.groupby("itemid").value.shift()
    refiling_weeks = categories.loc[previous.notna() & previous.ne(categories.value), "ts"].dt.to_period(WEEK_FREQ)
    weekly["category_refilings"] = refiling_weeks.value_counts().reindex(weekly.index, fill_value=0)

    weekly["psi_event"] = psi_by_week(event_root, views=views, wk=week, cfg=cfg)
    weekly["psi_frozen"] = psi_by_week(frozen_root, views=views, wk=week, cfg=cfg)
    weekly["incomplete_boundary_week"] = incomplete_boundary_weeks(weekly.index, ev.ts)
    return weekly
