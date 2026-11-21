import pandas as pd
from recs.models.knn import visitor_item_matrix

def test_visitor_cap_excludes_extreme_visitors():
    # ARRANGE
    tr = pd.DataFrame(
        [(1, 10), (1, 11)]
        + [(2, item) for item in range(1000, 1200)]
        + [(3, item) for item in range(2000, 2201)],
        columns=["visitor", "itemid"],
    )

    # ACT
    X, items = visitor_item_matrix(tr, cap=200)

    # ASSERT
    assert X.shape == (2, 202)
    assert X.nnz == 202
    assert set(items) == {10, 11, *range(1000, 1200)}

    # Verify that disabling the cap includes the extreme visitor.
    X_uncapped, items_uncapped = visitor_item_matrix(tr, cap=None)

    assert X_uncapped.shape == (3, 403)
    assert X_uncapped.nnz == 403
    assert set(range(2000, 2201)).issubset(set(items_uncapped))


def test_visitor_cap_counts_distinct_items_not_events():
    # ARRANGE
    tr = pd.DataFrame({
        "visitor": [1, 1, 1, 1, 2, 2, 3],
        "itemid":  [10, 10, 11, 11, 20, 21, 30],
    })

    # ACT
    X, items = visitor_item_matrix(tr, cap=2)

    # ASSERT
    assert X.shape == (2, 4)
    assert X.nnz == 4
    assert items.tolist() == [10, 11, 20, 21]