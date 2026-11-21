"""Evaluation from Section 3, cell 10; cfg is from load_config()."""

import numpy as np
import pandas as pd

def evaluate(w, rec, *, cfg) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    n = cfg["N_SLOTS"]
    t = w.tg.merge(rec, on=["visitor", "itemid"], how="left")
    t["hit"] = t["rank"].notna()
    t["gain"] = np.where(t.hit, 1 / np.log2(t["rank"].fillna(0) + 2), 0.0)
    per = t.groupby("visitor").agg(n=("hit", "size"), hits=("hit", "sum"), dcg=("gain", "sum"))
    per["recall"] = per.hits / per.n
    per["ndcg"] = per.dcg / np.cumsum(1 / np.log2(np.arange(n) + 2))[np.minimum(per.n.values, n) - 1]
    per = per.join(w.vis.set_index("visitor")[["returning", "seed_cold"]])
    out = {"recall@20": per.recall.mean(), "NDCG@20": per.ndcg.mean(),
           "recall@20 · new visitors": per.loc[~per.returning, "recall"].mean(),
           "recall@20 · returning": per.loc[per.returning, "recall"].mean(),
           "recall@20 · cold seed": per.loc[per.seed_cold, "recall"].mean(),
           "hit rate · carted items": t.loc[t.cart, "hit"].mean(), "hit rate · cold items": t.loc[t.cold, "hit"].mean(),
           "items shown": rec.itemid.nunique()}
    return out, per, t
