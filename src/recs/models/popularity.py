import pandas as pd

def popularity(tr, at, days, *, cfg) -> pd.Index:
    EVENT_WEIGHT = cfg["EVENT_WEIGHT"]
    t = tr[tr.ts >= at - pd.Timedelta(days=days)] if days else tr
    return pd.Series(EVENT_WEIGHT[t.ev.values]).groupby(t.itemid.values).sum().sort_values(ascending=False, kind="stable").index
