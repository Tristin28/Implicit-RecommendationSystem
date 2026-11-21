import pandas as pd
from pathlib import Path

from recs.config import load_config
from recs.data import load_events

def test_load_events_removes_duplicates(tmp_path):
    # ARRANGE: Create an isolated dataset for testing.
    project_root = Path(__file__).resolve().parents[1]

    cfg = load_config(project_root / "config/config.yaml")

    cfg["DATA_DIR"] = tmp_path
    cfg["RAW"] = tmp_path / "raw" / "retailrocket"
    cfg["PROCESSED"] = tmp_path / "processed"
    cfg["PSEUDONYM_KEY"] = b"test-only-key"

    cfg["RAW"].mkdir(parents=True)
    cfg["PROCESSED"].mkdir(parents=True)

    raw = pd.DataFrame({
        "timestamp": [
            1000, 1000, 1000, 1000,
            2000, 3000, 1000, 1000
        ],
        "visitorid": [
            10, 10, 10, 10,
            10, 10, 11, 10
        ],
        "event": [
            "view", "view",
            "addtocart", "addtocart",
            "addtocart", "transaction",
            "view", "view"
        ],
        "itemid": [
            100, 100, 100, 100,
            100, 100, 100, 101
        ],
        "transactionid": [
            None, None, None, None,
            None, 500, None, None
        ]
    })

    raw.to_csv(cfg["RAW"] / "events.csv", index=False)

    # ACT: Execute the actual packaged loader.
    ev, meta = load_events(cfg)

    # ASSERT: Verify duplicate detection.
    assert meta["raw_rows"] == 8
    assert meta["duplicates"] == 2

    assert meta["duplicates_by_type"].get("view", 0) == 1
    assert meta["duplicates_by_type"].get("addtocart", 0) == 1
    assert meta["duplicates_by_type"].get("transaction", 0) == 0

    # Verify the number of retained records.
    assert len(ev) == 6
    assert meta["raw_rows"] - meta["duplicates"] == len(ev)

    # Verify that legitimate interactions remain.
    assert ev["ev"].value_counts().to_dict() == {
        0: 3,  # Views
        1: 2,  # Add-to-carts
        2: 1   # Transactions
    }

    # Verify no duplicates remain.
    assert not ev.duplicated(subset=["ts", "visitor", "ev", "itemid"]).any()