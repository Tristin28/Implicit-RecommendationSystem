from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse as sp

_DEFAULT_CAP = object()

def visitor_item_matrix(tr, cap, min_item_visitors=1):
    pairs = tr[["visitor", "itemid"]].drop_duplicates()
    nv = pairs.groupby("visitor").size()
    keep_v = nv[(nv >= 2) & ((nv <= cap) if cap else True)].index
    pairs = pairs[pairs.visitor.isin(keep_v)]
    if min_item_visitors > 1:
        ni = pairs.groupby("itemid").size()
        pairs = pairs[pairs.itemid.isin(ni[ni >= min_item_visitors].index)]
    items = np.sort(pairs.itemid.unique())
    vids = np.sort(pairs.visitor.unique())
    X = sp.csr_matrix((np.ones(len(pairs), np.float32), (np.searchsorted(vids, pairs.visitor.values), np.searchsorted(items, pairs.itemid.values))),
                      shape=(len(vids), len(items)))
    return X, items


def fit_knn(tr, cap=_DEFAULT_CAP, k=None, blocks=8, *, cfg):
    '''Item-item cosine on visitor co-occurrence, top-k neighbours per item; computed in item blocks to bound memory.'''
    if cap is _DEFAULT_CAP:
        cap = cfg["MAX_ITEMS_PER_VISITOR"]
    if k is None:
        k = cfg["KNN_NEIGHBOURS"]
    X, items = visitor_item_matrix(tr, cap)
    deg = np.asarray(X.sum(0)).ravel()
    Xc = X.tocsc()
    R, C, V = [], [], []
    edges = np.linspace(0, len(items), blocks + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        B = (Xc[:, a:b].T @ X).tocsr()
        r = np.repeat(np.arange(b - a), np.diff(B.indptr))
        c = B.indices
        v = B.data / np.sqrt(deg[r + a] * deg[c])
        off = c != r + a
        r, c, v = r[off], c[off], v[off]
        cnt = np.bincount(r, minlength=b - a)
        heavy = cnt[r] > k
        if heavy.any():                                    # sort only the rows that have more than k neighbours
            hr, hc, hv = r[heavy], c[heavy], v[heavy]
            o = np.lexsort((hc, -hv, hr))
            hr, hc, hv = hr[o], hc[o], hv[o]
            s = (np.arange(len(hr)) - np.searchsorted(hr, hr)) < k
            r, c, v = np.r_[r[~heavy], hr[s]], np.r_[c[~heavy], hc[s]], np.r_[v[~heavy], hv[s]]
        R.append(r + a)
        C.append(c)
        V.append(v.astype(np.float32))
        del B
    S = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(len(items), len(items)))
    return SimpleNamespace(S=S, items=items, n_visitors=X.shape[0])


def context_matrix(w, items, w_hist):
    pos = pd.Series(np.arange(len(items)), index=items)
    vpos = pd.Series(np.arange(len(w.vis)), index=w.vis.visitor.values)
    rows = np.r_[np.arange(len(w.vis)), vpos.reindex(w.hist.visitor.values).values]
    cols = np.r_[pos.reindex(w.vis.seed.values).values, pos.reindex(w.hist.itemid.values).values]
    vals = np.r_[np.ones(len(w.vis)), np.full(len(w.hist), w_hist)]
    ok = ~np.isnan(cols) & (vals > 0)
    return sp.csr_matrix((vals[ok].astype(np.float32), (rows[ok], cols[ok].astype(int))), shape=(len(w.vis), len(items)))


def knn_cands(w, m, w_hist):
    sc = (context_matrix(w, m.items, w_hist) @ m.S).tocoo()
    return [(sc.row.astype(np.int64), m.items[sc.col], -sc.data.astype(np.float64))]
