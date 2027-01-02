"""Reconstruct, validate and fingerprint a Retailrocket knowledge release."""

import argparse
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import logging
import os
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

from recs.config import load_config
from recs.data import frame_sha256, get_raw
from recs.knowledge import OBSERVATION, load_knowledge, read_exclusion_register
from recs.knowledge_validation import validate_catalogue

DATASET = "retailrocket/ecommerce-dataset/versions/2"
SOURCE_SHA256 = {
    "category_tree.csv": "94e865eb0a3d48cbbfe3b79079018dd92509315c88f5fd8d00d0b4b5af434f5b",
    "item_properties_part1.csv": "30aad5aeca58b2dc27dcc73e1708565f5818e45adb3eb57401f91e87355b0b81",
    "item_properties_part2.csv": "d5e7d1a91dc40f522aeb596b267e6c87d8aed689a7192d12369cfb165eb987e5",
}
SNAPSHOT_CUTOFF = "2015-07-06T00:00:00Z"
SNAPSHOT_ITEMS = [100, 10000, 126993, 166861, 72]
FORMAT = "retailrocket-knowledge-v1"
RELEASE = "kg-v1.0"
LOGGER = logging.getLogger(__name__)


def _verified_sources(cfg):
    source_cfg = {**cfg, "KAGGLE_HANDLE": DATASET, "RAW_FILES": {}}
    for name, expected in SOURCE_SHA256.items():
        path = get_raw(name, source_cfg)
        with path.open("rb") as source:
            actual = file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{name}: source SHA-256 mismatch (expected {expected}, found {actual})")
        source_cfg["RAW_FILES"][name] = path
    LOGGER.info("Verified SHA-256 for all %d source files from %s", len(SOURCE_SHA256), DATASET)
    return source_cfg


def _observation_fingerprint(frame, columns):
    ordered = frame[columns].copy()
    timestamps = pd.DatetimeIndex(pd.to_datetime(ordered["ts"], utc=True))
    milliseconds = timestamps.as_unit("ms")
    if timestamps.hasnans or (timestamps != milliseconds).any():
        raise ValueError("Knowledge fingerprinting requires exact epoch-millisecond observation timestamps.")
    ordered["ts"] = milliseconds.asi8
    ordered["prop"] = ordered["prop"].astype("string")
    return frame_sha256(ordered.sort_values(["ts", "itemid", "prop"]))


def component_fingerprints(knowledge):
    """Hash canonical tables using the existing UTF-8 CSV hashing primitive."""
    taxonomy = knowledge.taxonomy[["categoryid", "parentid"]].astype("Int64")
    return {
        "taxonomy": frame_sha256(taxonomy.sort_values("categoryid")),
        "accepted_history": _observation_fingerprint(knowledge.properties, OBSERVATION),
        "applied_exclusions": _observation_fingerprint(knowledge.excluded_observations, [*OBSERVATION, "reason"]),
    }


def competency_results(knowledge):
    """Compare package answers with the independent RD3 notebook's reference answers."""
    same, sibling = knowledge.related_products(126993, SNAPSHOT_CUTOFF)
    answers = {
        "cq1": (
            [[1629, "resolved"], [424, "resolved"]],
            [list(knowledge.category_at(13169, cutoff)) for cutoff in
             ("2015-08-10T00:00:00Z", "2015-08-16T03:00:00Z")],
        ),
        "cq2": ([482, 578, 917, 1338, 1374], list(knowledge.descendants(1278))),
        "cq3": (
            {"same_category": [166861, 191581, 312904], "sibling_categories": [355424, 356024, 436686]},
            {"same_category": list(same), "sibling_categories": list(sibling)},
        ),
        "cq4": (
            {"available": [126993, 191581], "unavailable": [312904], "unknown": [166861]},
            {status: list(items) for status, items in knowledge.category_availability(126993, SNAPSHOT_CUTOFF).items()},
        ),
    }
    return {
        name: {"expected": expected, "observed": observed, "passed": observed == expected}
        for name, (expected, observed) in answers.items()
    }


def _manifest_fingerprint(fields):
    return sha256(json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def read_manifest(path):
    """Read a release manifest and verify its version and self-fingerprint."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError("Unsupported knowledge manifest format.")
    if manifest.get("dataset") != DATASET or manifest.get("source_sha256") != SOURCE_SHA256:
        raise ValueError("Knowledge manifest does not describe the pinned source dataset.")
    fields = {key: value for key, value in manifest.items() if key != "release_sha256"}
    if _manifest_fingerprint(fields) != manifest.get("release_sha256"):
        raise ValueError("Knowledge manifest self-fingerprint does not match.")
    if not isinstance(manifest.get("release"), str) or not manifest["release"]:
        raise ValueError("Knowledge release identifier is missing.")
    return manifest


def verify_manifest(expected, actual):
    different = [
        key for key in sorted(expected.keys() | actual.keys())
        if key not in expected or key not in actual or expected[key] != actual[key]
    ]
    if different:
        raise ValueError(f"Knowledge release fingerprint or validation evidence differs: {', '.join(different)}")


def _peak_rss_bytes():
    if sys.platform not in {"darwin", "linux"}:
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _recorded_change_path(manifest_path, manifest):
    if "taxonomy_change" not in manifest:
        return None
    change = manifest["taxonomy_change"]
    if not isinstance(change, dict) or set(change) != {"file", "sha256"}:
        raise ValueError("Knowledge manifest must identify its taxonomy change file and SHA-256.")
    name = change["file"]
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix != ".csv":
        raise ValueError("The taxonomy change must be a CSV next to the release manifest.")
    return manifest_path.with_name(name)


def validate_release(cfg, release, *, expected_manifest=None, taxonomy_change=None, inspect_category=None):
    """Verify sources once, then use one catalogue for competencies, integrity and the manifest."""
    started = perf_counter()
    cfg = _verified_sources(cfg)
    hashed = perf_counter()
    register = read_exclusion_register()
    if release == RELEASE and taxonomy_change is not None:
        raise ValueError(f"{RELEASE} uses the original taxonomy without a simulated change.")
    change = taxonomy_change.read_bytes() if taxonomy_change is not None else None
    knowledge = load_knowledge(
        cfg, exclusion_register=register, require_all_reviewed=True, taxonomy_change=change
    )
    loaded = perf_counter()
    if release == RELEASE and len(knowledge.excluded_observations) != 167:
        raise ValueError("kg-v1.0 must account for the original 167 exact reviewed observations.")
    answers = competency_results(knowledge)
    for name, result in answers.items():
        if not result["passed"]:
            raise ValueError(f"Competency question {name} failed: {result}")
    scored = perf_counter()
    LOGGER.info("Competency questions passed; validating the complete property history with SHACL")
    validation = asdict(validate_catalogue(
        knowledge, cutoff=SNAPSHOT_CUTOFF, item_ids=SNAPSHOT_ITEMS, load_seconds=loaded - hashed
    ))
    validated = perf_counter()
    timing = {key: validation.pop(key) for key in tuple(validation) if key.endswith("_seconds")}
    components = component_fingerprints(knowledge)
    manifest = {
        "format": FORMAT,
        "release": release,
        "dataset": DATASET,
        "source_sha256": SOURCE_SHA256,
        "component_sha256": components,
        "exclusion_register": {"file": "retailrocket_category_exclusions.csv", "sha256": sha256(register).hexdigest()},
        "properties": ["categoryid", "available"],
        "counts": {
            "taxonomy": len(knowledge.taxonomy),
            "accepted_history": len(knowledge.properties),
            "applied_exclusions": len(knowledge.excluded_observations),
        },
        "competency_questions": answers,
        "integrity": {
            "source_and_global_tabular_checks": "passed",
            "shacl": "passed",
            "snapshot_cutoff": SNAPSHOT_CUTOFF,
            "nominated_items": SNAPSHOT_ITEMS,
            "batch_size": 25_000,
            **validation,
        },
    }
    if change is not None:
        manifest["taxonomy_change"] = {"file": taxonomy_change.name, "sha256": sha256(change).hexdigest()}
    manifest["release_sha256"] = _manifest_fingerprint(manifest)
    if expected_manifest is not None:
        verify_manifest(expected_manifest, manifest)
    finished = perf_counter()
    timing.update(
        source_hash_seconds=hashed - started,
        competency_seconds=scored - loaded,
        manifest_seconds=finished - validated,
        total_seconds=finished - started,
    )
    result = {"manifest": manifest, "timing_seconds": timing, "peak_rss_bytes": _peak_rss_bytes()}
    if inspect_category is not None:
        parent = knowledge.taxonomy.set_index("categoryid").at[inspect_category, "parentid"]
        result["inspected_category"] = {
            "categoryid": inspect_category, "parentid": None if pd.isna(parent) else int(parent),
        }
    return result


def _write_json(path, value, *, mode="w"):
    with Path(path).open(mode, encoding="utf-8") as output:
        json.dump(value, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "verify", "check-proposal"):
        subparser = commands.add_parser(command)
        if command != "check-proposal":
            subparser.add_argument("manifest", type=Path)
        subparser.add_argument("--report", type=Path, default=os.environ.get("RECS_KNOWLEDGE_REPORT"))
        subparser.add_argument("--inspect-category", type=int)
    commands.choices["prepare"].add_argument("--release", default=RELEASE)
    commands.choices["prepare"].add_argument("--taxonomy-change", type=Path)
    commands.choices["check-proposal"].add_argument("--release", required=True)
    commands.choices["check-proposal"].add_argument("--taxonomy-change", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        manifest_path = getattr(args, "manifest", None)
        if args.report is not None and manifest_path is not None and args.report.resolve() == manifest_path.resolve():
            raise ValueError("The run report must use a different path from the release manifest.")
        expected = read_manifest(manifest_path) if args.command == "verify" else None
        if args.command == "prepare" and manifest_path.exists():
            raise FileExistsError(f"Knowledge manifest already exists: {manifest_path}")
        if expected is not None:
            release = expected["release"]
            change_path = _recorded_change_path(manifest_path, expected)
        else:
            release, change_path = args.release, args.taxonomy_change
        if change_path is not None and args.command == "prepare":
            if change_path.parent.resolve() != manifest_path.parent.resolve() or change_path.suffix != ".csv":
                raise ValueError("The taxonomy change must be a CSV next to the release manifest.")
        if args.report is not None and change_path is not None and args.report.resolve() == change_path.resolve():
            raise ValueError("The run report must use a different path from the taxonomy change.")
        result = validate_release(
            load_config(), release, expected_manifest=expected, taxonomy_change=change_path,
            inspect_category=args.inspect_category,
        )
        if args.command == "prepare":
            _write_json(manifest_path, result["manifest"], mode="x")
        if args.report is not None:
            _write_json(args.report, result)
        manifest = result["manifest"]
        LOGGER.info("Release SHA-256: %s", manifest["release_sha256"])
        if args.inspect_category is not None:
            LOGGER.info("Inspected category: %s", result["inspected_category"])
        LOGGER.info("Validated %d categories and %d accepted observations in %d SHACL batches; %d exact exclusions",
                    manifest["counts"]["taxonomy"], manifest["counts"]["accepted_history"],
                    manifest["integrity"]["batches"], manifest["counts"]["applied_exclusions"])
        LOGGER.info("Knowledge gate passed for %s in %.2f seconds (peak RSS %s bytes)",
                    release, result["timing_seconds"]["total_seconds"], result["peak_rss_bytes"])
        return 0
    except Exception as error:
        LOGGER.error("Knowledge gate failed: %s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
