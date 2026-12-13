import networkx as nx
import numpy as np
import pandas as pd

from recs.properties import asof, latest

def category_lookups(tree):
    """Parent and root lookups from cell 16; no graph is built at import time."""
    G = nx.DiGraph()
    G.add_nodes_from(tree.categoryid)
    G.add_edges_from((int(p), int(c)) for c, p in zip(tree.categoryid, tree.parentid) if pd.notna(p))
    parent = tree.dropna().set_index("categoryid").parentid.astype(int)
    roots = [n for n in G if G.in_degree(n) == 0]
    root_of = {d: r for r in roots for d in nx.descendants(G, r) | {r}}
    return parent, root_of


def category_tops(w, at, snapshot_at, depth_=30, *, props, parent, pop_days, cfg, fit_events=None):
    '''Per category (and per parent category), the warm items most popular over the look-back before `at`.
    Categories are read as of `snapshot_at` (None = ⚠ the latest snapshot, Trap 1 only).'''
    POP_DAYS = pop_days
    EVENT_WEIGHT = cfg["EVENT_WEIGHT"]
    cat = asof("categoryid", snapshot_at, props=props) if snapshot_at is not None else latest("categoryid", props=props)
    events = w.tr if fit_events is None else fit_events
    t = events[events.ts >= at - pd.Timedelta(days=POP_DAYS)] if POP_DAYS else events
    score = pd.Series(EVENT_WEIGHT[t.ev.values]).groupby(t.itemid.values).sum()
    cp = pd.DataFrame({"itemid": score.index, "w": score.values, "cat": cat.reindex(score.index).fillna(-1).astype(int).values})
    cp["par"] = parent.reindex(cp.cat.values).fillna(-1).astype(int).values
    tops = {}
    for level in ["cat", "par"]:
        top = cp[cp[level] >= 0].sort_values([level, "w"], ascending=[True, False], kind="stable")
        tops[level] = top.assign(r=top.groupby(level).cumcount()).query("r < @depth_")[[level, "itemid", "r"]]
    return tops, cat


def category_cands(w, tops, cat, *, parent):
    seed_cat = cat.reindex(w.vis.seed.values).fillna(-1).astype(int).values
    V = pd.DataFrame({"row": np.arange(len(w.vis)), "cat": seed_cat, "par": parent.reindex(seed_cat).fillna(-1).astype(int).values})
    out = []
    for level, off in [("cat", 1e3), ("par", 2e3)]:
        m = V[V[level] >= 0].merge(tops[level], on=level)
        out.append((m.row.values.astype(np.int64), m.itemid.values, off + m.r.values))
    return out
