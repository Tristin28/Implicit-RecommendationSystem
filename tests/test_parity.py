from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from recs.models.popularity import popularity
from recs.parity import check_batch_request_parity
from recs.recommend import cf_plus_category
from recs.serve import serve, serving_tables
from recs.window import make_window

@pytest.fixture
def parity_case():
    cfg = {
        "N_SLOTS": 4,
        "EVENT_WEIGHT": np.array([1.0, 2.0, 3.0]),
    }

    cutoff = pd.Timestamp("2015-09-04")

    tr = pd.DataFrame({
        "visitor": [1, 101, 102, 103, 104, 105],
        "itemid": [20, 10, 30, 40, 50, 60],
        "ev": [0] * 6,
        "ts": [cutoff - pd.Timedelta(days=1)] * 6,
    })

    te = pd.DataFrame({
        "visitor": [1, 1, 2, 2, 3, 3, 4, 4],
        "itemid": [10, 60, 10, 60, 70, 60, 99, 60],
        "ev": [0] * 8,
        "ts": [
            cutoff,
            cutoff + pd.Timedelta(hours=1),
        ] * 4,
    })

    window = make_window(tr, te, "parity")

    items = np.array([10, 20, 30, 40, 50, 60])

    knn = SimpleNamespace(
        items=items,
        S=csr_matrix([
            [0,    0.75, 0.5, 0.5, 0, 0],
            [0.75, 0,    0,   1,   0, 0],
            [0.5,  0,    0,   0,   0, 0],
            [0.5,  1,    0,   0,   0, 0],
            [0,    0,    0,   0,   0, 0],
            [0,    0,    0,   0,   0, 0],
        ], dtype=np.float32),
    )

    props = pd.DataFrame({
        "ts": [cutoff - pd.Timedelta(days=2)] * 7,
        "itemid": [10, 20, 30, 40, 50, 60, 70],
        "prop": ["categoryid"] * 7,
        "value": [1, 1, 1, 2, 3, 3, 1],
    })

    parent = pd.Series({
        1: 100,
        2: 100,
        3: 200,
    })

    pop = popularity(tr, cutoff, 14, cfg=cfg)

    batch, tops, cat = cf_plus_category(
        window,
        knn,
        pop,
        cutoff,
        cutoff,
        props=props,
        parent=parent,
        pop_days=14,
        w_hist=0.25,
        cfg=cfg,
    )

    pos, top_leaf, top_par, pop_list = serving_tables(
        knn, tops, pop, cfg=cfg
    )

    serve_kwargs = {
        "knn": knn,
        "pos": pos,
        "cat_test": cat,
        "top_leaf": top_leaf,
        "top_par": top_par,
        "pop_list": pop_list,
        "parent": parent,
        "w_hist": 0.25,
        "cfg": cfg,
    }

    return window, batch, serve_kwargs

def test_batch_request_parity(parity_case):
    window, batch, serve_kwargs = parity_case

    matched = check_batch_request_parity(
        window,
        batch,
        serve_kwargs,
        seed=3217,
    )

    assert matched == 4

@pytest.mark.parametrize(
    "seed, history, expected",
    [
        (10, [20], [40, 30, 50, 60]),
        (10, [], [20, 30, 40, 50]),
        (70, [], [10, 20, 30, 40]),
        (99, [], [10, 20, 30, 40]),
    ],
)
def test_request_order(
    parity_case,
    seed,
    history,
    expected,
):
    _, _, serve_kwargs = parity_case

    actual = serve(
        seed,
        history,
        **serve_kwargs,
    )

    assert actual == expected

def test_parity_rejects_reordered_batch(parity_case):
    window, batch, serve_kwargs = parity_case

    batch = batch.copy()

    mask = batch.visitor == 1

    batch.loc[mask, "rank"] = (
        3 - batch.loc[mask, "rank"]
    )

    with pytest.raises(
        ValueError,
        match="Batch-request parity failed",
    ):
        check_batch_request_parity(
            window,
            batch,
            serve_kwargs,
            seed=3217,
        )

