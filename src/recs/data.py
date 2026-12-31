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
    if filename in cfg.get("RAW_FILES", {}):
        return cfg["RAW_FILES"][filename]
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


def load_properties(cfg, *, verify_cache=False, validate_source=False) -> tuple[pd.DataFrame, dict]:
    '''Stream both property files in 32 MB blocks and keep only KEEP_PROPERTIES; cached as Parquet.'''
    _prepare_directories(cfg)
    PROCESSED = cfg["PROCESSED"]
    cache, meta = PROCESSED / "14_item_properties.parquet", PROCESSED / "14_item_properties_meta.json"
    if cache.exists() and meta.exists():
        properties, metadata = pd.read_parquet(cache), json.load(open(meta))
        if verify_cache or validate_source:
            source_properties, source_metadata = _read_raw_properties(cfg, validate_source=validate_source)
            try:
                # Parquet can round-trip timestamps at a different resolution.
                pd.testing.assert_frame_equal(properties, source_properties, check_dtype=False, check_exact=True)
            except AssertionError as error:
                raise ValueError(f"Property cache does not match the source CSVs: {cache}") from error
            if metadata != source_metadata:
                raise ValueError(f"Property cache metadata does not match the source CSVs: {meta}")
        return properties, metadata
    properties, metadata = _read_raw_properties(cfg, validate_source=validate_source)
    properties.to_parquet(cache)
    json.dump(metadata, open(meta, "w"))
    return properties, metadata


def _read_raw_properties(cfg, *, validate_source=False):
    KEEP_PROPERTIES = cfg["KEEP_PROPERTIES"]
    opts = pacsv.ConvertOptions(column_types={"timestamp": pa.int64(), "itemid": pa.int32(), "property": pa.string(), "value": pa.string()})
    keep, rows, codes, snapshots, items = [], 0, set(), set(), set()
    for f in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        for batch in pacsv.open_csv(get_raw(f, cfg), read_options=pacsv.ReadOptions(block_size=32 << 20), convert_options=opts):
            batch_snapshots = set(pc.unique(batch["timestamp"]).to_pylist())
            if validate_source:
                _check_source_property_keys(batch, batch_snapshots - snapshots, f)
            selected = batch.filter(pc.is_in(batch["property"], value_set=pa.array(KEEP_PROPERTIES)))
            if validate_source:
                _check_source_property_values(selected, f)
            rows += batch.num_rows
            codes.update(pc.unique(batch["property"]).to_pylist())
            snapshots.update(batch_snapshots)
            items.update(pc.unique(batch["itemid"]).to_pylist())
            keep.append(selected.to_pandas())
    p = pd.concat(keep, ignore_index=True)
    props = pd.DataFrame({"ts": pd.to_datetime(p.timestamp.values, unit="ms"), "itemid": p.itemid.values.astype(np.int32),
                          "prop": p.property.astype("category").values, "value": p.value.astype(np.int32).values})
    props = props.sort_values(["ts", "itemid"], kind="stable").reset_index(drop=True)
    m = {"rows": rows, "items": len(items), "codes": len(codes), "snapshots": sorted(snapshots)}
    return props, m


def _check_source_property_keys(batch, new_snapshots, source):
    if batch["timestamp"].null_count:
        raise ValueError(f"{source}: missing source property timestamp.")
    if batch["itemid"].null_count or pc.any(pc.less(batch["itemid"], 0)).as_py():
        raise ValueError(f"{source}: missing or negative source item identifier.")
    valid_property = pc.match_substring_regex(batch["property"], r"^(?:categoryid|available|[0-9]+)$")
    if not pc.all(pc.fill_null(valid_property, False)).as_py():
        invalid = batch.filter(pc.invert(pc.fill_null(valid_property, False))).slice(0, 3).to_pylist()
        raise ValueError(f"{source}: invalid source property identifier: {invalid}")
    for timestamp in new_snapshots:
        try:
            pd.Timestamp(timestamp, unit="ms").to_pydatetime()
        except (ValueError, OverflowError) as error:
            raise ValueError(f"{source}: invalid epoch-millisecond timestamp {timestamp}.") from error


def _check_source_property_values(batch, source):
    category = pc.equal(batch["property"], "categoryid")
    valid = pc.if_else(
        category, pc.match_substring_regex(batch["value"], r"^[0-9]+$"),
        pc.is_in(batch["value"], value_set=pa.array(["0", "1"])),
    )
    invalid = batch.filter(pc.invert(pc.fill_null(valid, False)))
    if invalid.num_rows:
        raise ValueError(f"{source}: invalid raw category or availability value: {invalid.slice(0, 3).to_pylist()}")
    # Guard the subsequent NumPy int32 conversion against wraparound.
    try:
        pc.cast(batch["value"], pa.int32(), safe=True)
    except pa.ArrowInvalid as error:
        raise ValueError(f"{source}: source property value outside int32 range: {error}") from error


def load_category_tree(cfg, *, validate_source=False):
    """Load the notebook's category table (Section 1, cell 4)."""
    _prepare_directories(cfg)
    path = get_raw("category_tree.csv", cfg)
    if not validate_source:
        return pd.read_csv(path).astype({"categoryid": "int32"})
    raw = pd.read_csv(path, dtype="string", keep_default_na=False)
    for column in ("categoryid", "parentid"):
        ids = raw[column]
        valid = ids.str.fullmatch(r"[0-9]+") & pd.to_numeric(ids, errors="coerce").between(0, np.iinfo(np.int32).max)
        if column == "parentid":
            valid |= ids.eq("")  # A blank source parent denotes a root.
        if not valid.all():
            raise ValueError(f"category_tree.csv: invalid raw {column}: {raw.loc[~valid].head().to_dict('records')}")
    return raw.assign(categoryid=raw["categoryid"].astype("int32"),
                      parentid=raw["parentid"].replace("", pd.NA).astype("Int32"))
