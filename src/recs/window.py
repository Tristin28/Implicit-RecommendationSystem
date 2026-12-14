from types import SimpleNamespace
import numpy as np
import pandas as pd
import hashlib 

def KEY(v, i):
    return (np.asarray(v, dtype=np.int64) << 20) | np.asarray(i, dtype=np.int64)   # a (visitor, item) pair as one integer

def make_window(tr: pd.DataFrame, te: pd.DataFrame, name: str) -> SimpleNamespace:
    '''Seeded protocol. Seed = the visitor's first event in the window; context = the seed plus everything the visitor
    did before the window; target = every other item they view, cart or buy later in the window.'''
    te = te.sort_values(["visitor", "ts"], kind="stable")
    v, it = te.visitor.values, te.itemid.values
    first = np.ones(len(v), dtype=bool)
    first[1:] = v[1:] != v[:-1]
    seed_of = pd.Series(it[first], index=v[first])
    hist = tr.loc[tr.visitor.isin(seed_of.index), ["visitor", "itemid"]].drop_duplicates()
    later = (~first) & (it != seed_of.reindex(v).values) & ~pd.Index(KEY(v, it)).isin(KEY(hist.visitor, hist.itemid))
    tg = (pd.DataFrame({"visitor": v[later], "itemid": it[later], "cart": te.ev.values[later] > 0})
          .groupby(["visitor", "itemid"], sort=False).cart.max().reset_index())
    warm = pd.Index(tr.itemid.unique())
    tg["cold"] = ~tg.itemid.isin(warm)
    vis = pd.DataFrame({"visitor": tg.visitor.unique()})
    vis["seed"] = seed_of.reindex(vis.visitor).values
    vis["returning"] = vis.visitor.isin(hist.visitor.unique())
    vis["seed_cold"] = ~vis.seed.isin(warm)
    hist = hist[hist.visitor.isin(vis.visitor)]
    excl = pd.Index(np.r_[KEY(vis.visitor, vis.seed), KEY(hist.visitor, hist.itemid)])   # never recommend the context back
    return SimpleNamespace(name=name, tr=tr, vis=vis, tg=tg, hist=hist, excl=excl, warm=warm, n_active=len(seed_of))

def holdout_fingerprint(window):
    seeds = (window.vis[["visitor", "seed"]].rename(columns={"seed": "itemid"}).assign(role="seed"))

    targets = (window.tg[["visitor", "itemid"]].assign(role="target"))

    holdout = pd.concat([seeds, targets])

    return hashlib.sha256(holdout.to_csv(index=False).encode()).hexdigest()

class HoldoutChangedError(ValueError):
    pass

def verify_holdout(window, expected):
    actual = holdout_fingerprint(window)

    if actual != expected:
        raise HoldoutChangedError(f"Holdout fingerprint changed: " f"expected {expected}, found {actual}")

    return actual
