from types import SimpleNamespace
import pandas as pd
import pytest

from recs.window import holdout_fingerprint, verify_holdout, HoldoutChangedError

@pytest.fixture
def holdout():
    return SimpleNamespace(
        vis=pd.DataFrame({
            "visitor": [1, 2],
            "seed": [10, 20],
        }),
        tg=pd.DataFrame({
            "visitor": [1, 1, 2],
            "itemid": [11, 12, 21],
        }),
    )

def test_verify_unchanged_holdout(holdout):
    expected = holdout_fingerprint(holdout)

    actual = verify_holdout(holdout, expected)

    assert actual == expected

def test_verify_modified_holdout(holdout):
    expected = holdout_fingerprint(holdout)

    holdout.tg.loc[0, "itemid"] = 99

    with pytest.raises(HoldoutChangedError):
        verify_holdout(holdout, expected)