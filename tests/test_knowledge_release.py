from dataclasses import replace
from hashlib import sha256
import json

import pandas as pd
import pytest

from recs import knowledge_release as release
from recs.knowledge import apply_taxonomy_change, load_knowledge


@pytest.fixture
def release_input(tmp_path, monkeypatch):
    monkeypatch.delenv("RECS_KNOWLEDGE_REPORT", raising=False)
    raw = tmp_path / "raw"
    raw.mkdir()
    files = {
        "category_tree.csv": "categoryid,parentid\n20,10\n10,\n",
        "item_properties_part1.csv": "timestamp,itemid,property,value\n0,1,categoryid,10\n1000,1,categoryid,999\n",
        "item_properties_part2.csv": "timestamp,itemid,property,value\n2000,1,categoryid,20\n0,1,available,0\n",
    }
    for name, value in files.items():
        (raw / name).write_text(value)
    cfg = {"RAW": raw, "PROCESSED": tmp_path / "processed", "KAGGLE_HANDLE": "original-model-config"}
    pinned = {name: sha256(value.encode()).hexdigest() for name, value in files.items()}
    register = b"ts,itemid,prop,value,reason\n1970-01-01 00:00:01,1,categoryid,999,documented\n"
    monkeypatch.setattr(release, "SOURCE_SHA256", pinned)
    monkeypatch.setattr(release, "read_exclusion_register", lambda: register)
    monkeypatch.setattr(release, "load_config", lambda: cfg)
    monkeypatch.setattr(release, "SNAPSHOT_CUTOFF", "1970-01-01T00:00:01Z")
    monkeypatch.setattr(release, "SNAPSHOT_ITEMS", [1])
    return cfg


def _check_fixture_temporal_answers(knowledge):
    observed = [list(knowledge.category_at(1, f"1970-01-01T00:00:0{seconds}Z")) for seconds in range(3)]
    expected = [[10, "resolved"], [None, "unresolved"], [20, "resolved"]]
    return {"temporal_fixture": {"expected": expected, "observed": observed, "passed": observed == expected}}


def test_prepare_and_verify_reconstruct_the_same_manifest_with_one_load_each(release_input, monkeypatch, tmp_path):
    loads = []
    identities = []
    validate_catalogue = release.validate_catalogue
    component_fingerprints = release.component_fingerprints

    def checked_competencies(knowledge):
        identities.append(id(knowledge))
        return _check_fixture_temporal_answers(knowledge)

    def checked_load(cfg, **kwargs):
        assert cfg["KAGGLE_HANDLE"] == release.DATASET
        knowledge = load_knowledge(cfg, **kwargs)
        loads.append(id(knowledge))
        return knowledge

    def checked_validation(knowledge, **kwargs):
        identities.append(id(knowledge))
        return validate_catalogue(knowledge, **kwargs)

    def checked_fingerprints(knowledge):
        identities.append(id(knowledge))
        return component_fingerprints(knowledge)

    monkeypatch.setattr(release, "load_knowledge", checked_load)
    monkeypatch.setattr(release, "competency_results", checked_competencies)
    monkeypatch.setattr(release, "validate_catalogue", checked_validation)
    monkeypatch.setattr(release, "component_fingerprints", checked_fingerprints)
    manifest_path = tmp_path / "manifest.json"
    report_path = tmp_path / "report.json"
    assert release.main(["prepare", str(manifest_path), "--release", "fixture"]) == 0
    manifest = release.read_manifest(manifest_path)
    assert manifest["counts"] == {"taxonomy": 2, "accepted_history": 3, "applied_exclusions": 1}
    assert manifest["integrity"]["snapshot_links"] == 0
    assert manifest["integrity"]["shacl"] == "passed"
    assert "timing_seconds" not in manifest

    # Rebuild from source with no processed cache.
    for path in release_input["PROCESSED"].iterdir():
        path.unlink()
    assert release.main(["verify", str(manifest_path), "--report", str(report_path)]) == 0
    assert json.loads(report_path.read_text())["manifest"] == manifest
    assert len(loads) == 2
    assert identities == [loads[0]] * 3 + [loads[1]] * 3


def test_fingerprints_pin_table_content_but_ignore_input_order(release_input):
    knowledge = load_knowledge(
        release_input, exclusion_register=release.read_exclusion_register(), require_all_reviewed=True
    )
    expected = release.component_fingerprints(knowledge)
    columns = list(reversed(knowledge.properties.columns))
    timestamps = pd.to_datetime(knowledge.properties["ts"], utc=True).dt.tz_convert("Europe/Malta")
    reordered = replace(
        knowledge, taxonomy=knowledge.taxonomy.iloc[::-1],
        properties=knowledge.properties.assign(ts=timestamps).iloc[::-1][columns],
    )
    assert release.component_fingerprints(reordered) == expected

    for field, frame, component in [
        ("taxonomy", knowledge.taxonomy.assign(parentid=knowledge.taxonomy["parentid"].fillna(20)), "taxonomy"),
        ("properties", knowledge.properties.assign(value=knowledge.properties["value"] + 1), "accepted_history"),
        ("excluded_observations", knowledge.excluded_observations.assign(reason="edited"), "applied_exclusions"),
    ]:
        changed = release.component_fingerprints(replace(knowledge, **{field: frame}))
        assert [key for key in changed if changed[key] != expected[key]] == [component]


def test_locally_supplied_source_mismatch_fails_before_load_or_manifest(release_input, monkeypatch, tmp_path, caplog):
    path = release_input["RAW"] / "category_tree.csv"
    path.write_text(path.read_text() + "\n")
    monkeypatch.setattr(release, "load_knowledge", lambda *args, **kwargs: pytest.fail("Used unverified data"))
    manifest = tmp_path / "manifest.json"
    assert release.main(["prepare", str(manifest), "--release", "fixture"]) == 1
    assert "category_tree.csv: source SHA-256 mismatch" in caplog.text
    assert not manifest.exists()


def test_missing_pinned_source_fails(release_input, monkeypatch):
    (release_input["RAW"] / "category_tree.csv").unlink()

    monkeypatch.setattr(release, "get_raw", lambda filename, cfg: cfg["RAW"] / filename)
    with pytest.raises(FileNotFoundError, match="category_tree.csv"):
        release.validate_release(release_input, "fixture")


def test_unexpected_integrity_error_fails_gate_even_when_raw_hash_matches(release_input, tmp_path, caplog):
    path = release_input["RAW"] / "item_properties_part2.csv"
    path.write_text(path.read_text().replace("categoryid,20", "categoryid,998"))
    release.SOURCE_SHA256[path.name] = sha256(path.read_bytes()).hexdigest()
    assert release.main(["prepare", str(tmp_path / "manifest.json"), "--release", "fixture"]) == 1
    assert "unexpected category references" in caplog.text


def test_shacl_failure_propagates_without_preparing_release(release_input, monkeypatch, tmp_path, caplog):
    def failed_validation(*args, **kwargs):
        raise ValueError("Dated observations failed SHACL validation")

    monkeypatch.setattr(release, "competency_results", _check_fixture_temporal_answers)
    monkeypatch.setattr(release, "validate_catalogue", failed_validation)
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "report.json"
    assert release.main(["prepare", str(manifest), "--release", "fixture", "--report", str(report)]) == 1
    assert "failed SHACL validation" in caplog.text
    assert not manifest.exists()
    assert not report.exists()


def test_verify_rejects_a_mismatching_component_even_with_a_valid_manifest_digest(release_input, monkeypatch, tmp_path):
    monkeypatch.setattr(release, "competency_results", _check_fixture_temporal_answers)
    path = tmp_path / "manifest.json"
    assert release.main(["prepare", str(path), "--release", "fixture"]) == 0
    original = release.read_manifest(path)
    altered = {key: value for key, value in original.items() if key != "release_sha256"}
    altered["component_sha256"]["taxonomy"] = "0" * 64
    altered["release_sha256"] = release._manifest_fingerprint(altered)
    path.write_text(json.dumps(altered))
    assert release.main(["verify", str(path)]) == 1
    assert release.read_manifest(path) == altered


def _change(category, original, new):
    return f"categoryid,expected_parentid,new_parentid\n{category},{original},{new}\n".encode()


def test_taxonomy_change_copies_the_source_and_checks_the_old_parent(release_input):
    original = load_knowledge(release_input, exclusion_register=release.read_exclusion_register()).taxonomy
    before = original.copy()
    changed = apply_taxonomy_change(original, _change(20, 10, 30))
    assert changed.set_index("categoryid").at[20, "parentid"] == 30
    pd.testing.assert_frame_equal(original, before)
    with pytest.raises(ValueError, match="expected original parent 21, found 10"):
        apply_taxonomy_change(original, _change(20, 21, 30))


@pytest.mark.parametrize(("new_parent", "error"), [
    (999999, "Unexpected taxonomy parent reference"),
    (20, "Unexpected cycle"),
])
def test_invalid_proposal_fails_the_gate_before_queries_or_fingerprints(
    release_input, monkeypatch, tmp_path, caplog, new_parent, error,
):
    monkeypatch.setattr(release, "competency_results", lambda _: pytest.fail("Queried invalid knowledge"))
    monkeypatch.setattr(release, "component_fingerprints", lambda _: pytest.fail("Fingerprinted invalid knowledge"))
    change = tmp_path / "simulation.csv"
    change.write_bytes(_change(20, 10, new_parent))
    report = tmp_path / "report.json"
    assert release.main([
        "check-proposal", "--release", "fixture", "--taxonomy-change", str(change), "--report", str(report),
    ]) == 1
    assert error in caplog.text
    assert not report.exists()


def test_reconstruct_both_versions_with_unchanged_original_inputs(release_input, monkeypatch, tmp_path):
    monkeypatch.setattr(release, "competency_results", _check_fixture_temporal_answers)
    tree = release_input["RAW"] / "category_tree.csv"
    tree.write_bytes(tree.read_bytes() + b"30,\n")
    release.SOURCE_SHA256[tree.name] = sha256(tree.read_bytes()).hexdigest()
    original_bytes = tree.read_bytes()
    original_path, revised_path = tmp_path / "original.json", tmp_path / "revised.json"
    change, report = tmp_path / "simulation.csv", tmp_path / "run.json"
    change.write_bytes(_change(20, 10, 30))
    assert release.main(["prepare", str(original_path), "--release", "original"]) == 0
    assert release.main([
        "prepare", str(revised_path), "--release", "revised", "--taxonomy-change", str(change),
    ]) == 0
    original_manifest = original_path.read_bytes()
    original, revised = map(release.read_manifest, (original_path, revised_path))
    assert "taxonomy_change" not in original
    assert revised["taxonomy_change"] == {"file": change.name, "sha256": sha256(change.read_bytes()).hexdigest()}
    for key in ("source_sha256", "exclusion_register", "competency_questions", "counts"):
        assert original[key] == revised[key]
    assert original["release_sha256"] != revised["release_sha256"]
    for component in ("taxonomy", "accepted_history", "applied_exclusions"):
        assert (original["component_sha256"][component] != revised["component_sha256"][component]) == (
            component == "taxonomy"
        )
    for path, manifest, parent in ((revised_path, revised, 30), (original_path, original, 10), (revised_path, revised, 30)):
        assert release.main(["verify", str(path), "--inspect-category", "20", "--report", str(report)]) == 0
        observed = json.loads(report.read_bytes())
        assert observed["manifest"] == manifest
        assert observed["inspected_category"] == {"categoryid": 20, "parentid": parent}
    assert tree.read_bytes() == original_bytes
    assert original_path.read_bytes() == original_manifest

    # A byte change with identical semantic content still invalidates the release.
    change.write_bytes(change.read_bytes().replace(b"\n", b"\r\n"))
    assert release.main(["verify", str(revised_path)]) == 1
    change.unlink()
    assert release.main(["verify", str(revised_path)]) == 1
    assert release.main(["verify", str(tmp_path / "missing.json")]) == 1
