import pandas as pd
from types import SimpleNamespace

from recs.category import category_cands

def test_missing_parent_category_is_handled():
    # ARRANGE
    # Category 10 has parent 1.
    # Category 99 is absent from the category tree.
    parent = pd.Series({10: 1})

    # Seed products and their known categories.
    cat = pd.Series({
        100: 99,
        200: 10
    })

    w = SimpleNamespace(
        vis=pd.DataFrame({
            "seed": [100, 200]
        })
    )

    # Precomputed category fallback lists.
    tops = {
        "cat": pd.DataFrame({
            "cat": [99, 10],
            "itemid": [901, 902],
            "r": [0, 0]
        }),
        "par": pd.DataFrame({
            "par": [1],
            "itemid": [903],
            "r": [0]
        })
    }

    # ACT
    result = category_cands(w, tops, cat, parent=parent)

    cat_rows, cat_items, _ = result[0]
    par_rows, par_items, _ = result[1]

    # ASSERT
    assert list(zip(cat_rows, cat_items)) == [(0, 901),(1, 902)]

    assert list(zip(par_rows, par_items)) == [(1, 903)]