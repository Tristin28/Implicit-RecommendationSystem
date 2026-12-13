import numpy as np
import pandas as pd

from recs.category import category_cands, category_tops
from recs.models.knn import knn_cands
from recs.properties import asof, latest
from recs.window import KEY


def recommend(w, cands, pop_items, n=None, *, cfg) -> pd.DataFrame:
    '''Merge candidate lists (row, item, priority; lower is better), drop the context and duplicates, pad with popularity, keep n.'''
    if n is None:
        n = cfg["N_SLOTS"]
    P = np.asarray(pop_items[: n + 40])
    cands = list(cands) + [(np.repeat(np.arange(len(w.vis)), len(P)), np.tile(P, len(w.vis)), np.tile(1e6 + np.arange(len(P)), len(w.vis)))]
    rows, items, prio = (np.concatenate(x) for x in zip(*cands))
    k = KEY(w.vis.visitor.values[rows], items)
    keep = ~pd.Index(k).isin(w.excl)
    rows, items, prio, k = rows[keep], items[keep], prio[keep], k[keep]
    o = np.lexsort((items, prio, rows))
    rows, items, k = rows[o], items[o], k[o]     # ties broken by item id
    first = ~pd.Index(k).duplicated()
    rows, items = rows[first], items[first]
    rank = pd.Series(rows).groupby(rows).cumcount().values
    s = rank < n
    return pd.DataFrame({"visitor": w.vis.visitor.values[rows[s]], "itemid": items[s], "rank": rank[s]})


def cf_plus_category(w, m, pop, at, snapshot_at, *, props, parent, pop_days, w_hist, cfg, fit_events=None):
    """Cell 18 composition with explicit property, category, and validation state."""
    W_HIST = w_hist
    tops, cat = category_tops(
        w, at, snapshot_at, props=props, parent=parent, pop_days=pop_days, cfg=cfg, fit_events=fit_events,
    )
    return recommend(w, knn_cands(w, m, W_HIST) + category_cands(w, tops, cat, parent=parent), pop, cfg=cfg), tops, cat


def with_new_items(w, rec, cat, snapshot_at, R, *, props, listed, cfg):
    '''Reserve the last R slots for never-clicked items in the seed's category: available first, most recently listed first.'''
    if R == 0:
        return rec
    N_SLOTS = cfg["N_SLOTS"]
    av = asof("available", snapshot_at, props=props) if snapshot_at is not None else latest("available", props=props)
    li = listed[listed <= snapshot_at] if snapshot_at is not None else listed
    pool = pd.DataFrame({"cat": cat}).join(av.rename("avail")).join(li.rename("listed"), how="inner")
    pool = pool[~pool.index.isin(w.warm)].assign(avail=lambda d: d.avail.fillna(0))
    pool = pool.sort_values(["cat", "avail", "listed"], ascending=[True, False, False], kind="stable")
    pool = pool.assign(r=pool.groupby("cat").cumcount()).query("r < 3 * @R").reset_index(names="itemid")
    seed_cat = cat.reindex(w.vis.seed.values).fillna(-1).astype(int).values
    c = pd.DataFrame({"visitor": w.vis.visitor.values, "cat": seed_cat}).query("cat >= 0").merge(pool[["cat", "itemid", "r"]], on="cat")
    c = c[~pd.Index(KEY(c.visitor, c.itemid)).isin(w.excl)].sort_values(["visitor", "r"], kind="stable")
    c = c.assign(rr=c.groupby("visitor").cumcount()).query("rr < @R")
    n_new = c.groupby("visitor").size()
    base = rec[rec["rank"] < N_SLOTS - n_new.reindex(rec.visitor).fillna(0).values]
    new = c.assign(rank=N_SLOTS - n_new.reindex(c.visitor).values + c.rr)[["visitor", "itemid", "rank"]]
    return pd.concat([base, new], ignore_index=True).drop_duplicates(["visitor", "itemid"])
