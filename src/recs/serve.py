import numpy as np
import pandas as pd
import scipy.sparse as sp


def serving_tables(knn, tops_test, pop_test, *, cfg):
    """Precomputed tables immediately before serve() in cell 18."""
    N_SLOTS = cfg["N_SLOTS"]
    pos = pd.Series(np.arange(len(knn.items)), index=knn.items)
    top_leaf = tops_test["cat"].groupby("cat").itemid.apply(list).to_dict()
    top_par = tops_test["par"].groupby("par").itemid.apply(list).to_dict()
    pop_list = list(pop_test[:N_SLOTS + 40])
    return pos, top_leaf, top_par, pop_list


def serve(seed, history=(), *, knn, pos, cat_test, top_leaf, top_par, pop_list, parent, w_hist, cfg):
    """Score one request with the notebook's precomputed model and lookup tables."""
    W_HIST = w_hist
    N_SLOTS = cfg["N_SLOTS"]
    ctx = [seed] + list(history)
    p = pos.reindex(ctx).values
    ok = ~np.isnan(p)
    out = []
    if ok.any():
        q = sp.csr_matrix((np.r_[1.0, np.full(len(ctx) - 1, W_HIST)][ok].astype(np.float32), (np.zeros(ok.sum(), int), p[ok].astype(int))),
                          shape=(1, len(knn.items))) @ knn.S
        out = list(knn.items[q.indices[np.lexsort((knn.items[q.indices], -q.data.astype(np.float64)))]])
    c = int(cat_test.get(seed, -1))
    out += top_leaf.get(c, []) + top_par.get(int(parent.get(c, -1)), []) + pop_list
    recs, seen = [], set(ctx)
    for i in out:
        if i not in seen:
            recs.append(i)
            seen.add(i)
        if len(recs) == N_SLOTS:
            break
    return recs
