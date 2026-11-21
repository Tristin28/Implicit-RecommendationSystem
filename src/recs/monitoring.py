"""Weekly PSI from Section 6, cell 26."""

import numpy as np
import pandas as pd

def psi_by_week(root, *, views, wk, cfg):
    """Cell 26 PSI; pass views = ev.ev.values == 0 and wk = ev.ts.dt.to_period("W-SUN")."""
    FREEZE_DATE = cfg["FREEZE_DATE"]
    k = views & (root >= 0)
    mix = pd.crosstab(wk[k], root[k], normalize="index")
    ref = mix.loc[[w_ for w_ in mix.index if FREEZE_DATE - pd.Timedelta(days=28) <= w_.start_time < FREEZE_DATE]].mean()
    return pd.Series([float(np.sum((mix.loc[w_] - ref) * np.log((mix.loc[w_] + 1e-6) / (ref + 1e-6)))) for w_ in mix.index], index=mix.index)
