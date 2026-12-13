import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.compute as pc

EVENTS = ["view", "addtocart", "transaction"]  # stored as codes 0, 1, 2


def frame_sha256(frame: pd.DataFrame) -> str:
    """Hash the CSV serialization of the effective rows in their existing order."""
    digest = hashlib.sha256()

    class HashWriter:
        def write(self, text):
            digest.update(text.encode("utf-8"))

    frame.to_csv(HashWriter(), index=False, lineterminator="\n")
    return digest.hexdigest()


def _prepare_directories(cfg):
    """Directory setup from notebook Section 0, cell 2, deferred until loading."""
    RAW, PROCESSED = cfg["RAW"], cfg["PROCESSED"]
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

def get_raw(filename: str, cfg) -> Path:
    RAW = cfg["RAW"]
    KAGGLE_HANDLE = cfg["KAGGLE_HANDLE"]
    local = RAW / filename
    if local.exists():
        return local
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_HANDLE, path=filename))


def load_events(cfg) -> tuple[pd.DataFrame, dict]:
    '''All events, exact duplicates dropped, visitors pseudonymised with a keyed hash; cached as Parquet.'''
    _prepare_directories(cfg)
    PROCESSED = cfg["PROCESSED"]
    PSEUDONYM_KEY = cfg["PSEUDONYM_KEY"]
    cache, meta = PROCESSED / "14_events.parquet", PROCESSED / "14_events_meta.json"
    key_id = hashlib.sha256(PSEUDONYM_KEY).hexdigest()[:8]                # which key made the cache (never the key itself)
    if cache.exists() and meta.exists() and json.load(open(meta)).get("key_id") == key_id:
        return pd.read_parquet(cache), json.load(open(meta))
    raw = pd.read_csv(get_raw("events.csv", cfg), dtype={"timestamp": "int64", "visitorid": "int64", "event": "category",
                                                     "itemid": "int32", "transactionid": "float64"})
    n_raw = len(raw)
    dup = raw.duplicated(["timestamp", "visitorid", "event", "itemid"])
    dup_by_type = raw.loc[dup, "event"].astype(str).value_counts().to_dict()
    raw = raw[~dup]
    # ---- governance on load: keyed BLAKE2b of the source id, then its rank → an int32 pseudonym; the source id is dropped.
    # Without PSEUDONYM_KEY the mapping cannot be rebuilt; with the default teaching key, anyone holding the notebook can.
    ids = np.unique(raw.visitorid.values)
    digest = np.array([int.from_bytes(hashlib.blake2b(str(i).encode(), key=PSEUDONYM_KEY, digest_size=8).digest(), "big") for i in ids], dtype=np.uint64)
    pseudonym = np.empty(len(ids), np.int32)
    pseudonym[np.argsort(digest, kind="stable")] = np.arange(len(ids), dtype=np.int32)
    ev = pd.DataFrame({"ts": pd.to_datetime(raw.timestamp.values, unit="ms"),
                       "visitor": pseudonym[np.searchsorted(ids, raw.visitorid.values)],
                       "ev": raw.event.astype(str).map({e: i for i, e in enumerate(EVENTS)}).astype(np.int8).values,
                       "itemid": raw.itemid.values,
                       "order_id": raw.transactionid.astype("Int32").values})
    ev = ev.sort_values(["ts", "visitor"], kind="stable").reset_index(drop=True)
    ev.to_parquet(cache)
    m = {"raw_rows": n_raw, "duplicates": n_raw - len(ev), "duplicates_by_type": dup_by_type, "key_id": key_id}
    json.dump(m, open(meta, "w"))
    return ev, m


def load_properties(cfg) -> tuple[pd.DataFrame, dict]:
    '''Stream both property files in 32 MB blocks and keep only KEEP_PROPERTIES; cached as Parquet.'''
    _prepare_directories(cfg)
    PROCESSED = cfg["PROCESSED"]
    KEEP_PROPERTIES = cfg["KEEP_PROPERTIES"]
    cache, meta = PROCESSED / "14_item_properties.parquet", PROCESSED / "14_item_properties_meta.json"
    if cache.exists() and meta.exists():
        return pd.read_parquet(cache), json.load(open(meta))
    opts = pacsv.ConvertOptions(column_types={"timestamp": pa.int64(), "itemid": pa.int32(), "property": pa.string(), "value": pa.string()})
    keep, rows, codes, snapshots, items = [], 0, set(), set(), set()
    for f in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        for batch in pacsv.open_csv(get_raw(f, cfg), read_options=pacsv.ReadOptions(block_size=32 << 20), convert_options=opts):
            rows += batch.num_rows
            codes.update(pc.unique(batch["property"]).to_pylist())
            snapshots.update(pc.unique(batch["timestamp"]).to_pylist())
            items.update(pc.unique(batch["itemid"]).to_pylist())
            keep.append(batch.filter(pc.is_in(batch["property"], value_set=pa.array(KEEP_PROPERTIES))).to_pandas())
    p = pd.concat(keep, ignore_index=True)
    props = pd.DataFrame({"ts": pd.to_datetime(p.timestamp.values, unit="ms"), "itemid": p.itemid.values.astype(np.int32),
                          "prop": p.property.astype("category").values, "value": p.value.astype(np.int32).values})
    props = props.sort_values(["ts", "itemid"], kind="stable").reset_index(drop=True)
    props.to_parquet(cache)
    m = {"rows": rows, "items": len(items), "codes": len(codes), "snapshots": sorted(snapshots)}
    json.dump(m, open(meta, "w"))
    return props, m


def load_category_tree(cfg):
    """Load the notebook's category table (Section 1, cell 4)."""
    _prepare_directories(cfg)
    return pd.read_csv(get_raw("category_tree.csv", cfg)).astype({"categoryid": "int32"})
