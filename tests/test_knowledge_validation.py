from dataclasses import replace

import pandas as pd
import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, SKOS

from recs.knowledge import OBSERVATION, RR, build_knowledge, load_knowledge
from recs.knowledge_validation import (
    CATALOGUE,
    HISTORY_SHAPES,
    _check_shapes,
    _load_shapes,
    _project_batch,
    validate_knowledge,
    validate_rdf,
    validate_snapshot,
)


@pytest.fixture
def catalogue():
    props = pd.DataFrame([
        ("2015-05-10", 1, "categoryid", 10),
        ("2015-05-17", 1, "categoryid", 999),
        ("2015-05-24", 1, "categoryid", 20),
        ("2015-05-10", 2, "available", 0),
    ], columns=OBSERVATION)
    props["ts"] = pd.to_datetime(props["ts"])
    tree = pd.DataFrame({"categoryid": [10, 20, 30], "parentid": [None, 10, None]})
    reviewed = props.loc[props["value"].eq(999)].assign(reason="category_not_in_taxonomy")
    return props, tree, reviewed


def test_snapshot_accepts_roots_missing_categories_and_reviewed_unresolved_refs(catalogue):
    props, tree, reviewed = catalogue
    knowledge = build_knowledge(props, tree, known_exclusions=reviewed)
    snapshot = knowledge.snapshot("2015-05-17", item_ids=[1, 2, 3])
    validate_snapshot(knowledge, snapshot)
    assert snapshot.items["category_status"].to_dict() == {1: "unresolved", 2: "no_observation"}
    assert snapshot.items["categoryid"].isna().all()
    assert "categoryAsOf" not in snapshot.rdf
    assert knowledge.category_at(1, "2015-05-24") == (20, "resolved")


@pytest.mark.parametrize(("edge", "message"), [
    ((20, 30), "MaxCountConstraintComponent"),
    ((30, 999), "ClassConstraintComponent"),
    ((10, 20), "Unexpected cycle"),
])
def test_rdf_rejects_bad_parent_edges(catalogue, edge, message):
    props, tree, reviewed = catalogue
    knowledge = build_knowledge(props, tree, known_exclusions=reviewed)
    snapshot = knowledge.snapshot("2015-05-24", item_ids=[])
    graph = Graph().parse(data=snapshot.rdf, format="nt")
    child, parent = (URIRef(f"{RR}cat/{identifier}") for identifier in edge)
    graph.add((child, SKOS.broader, parent))
    with pytest.raises(ValueError, match=message):
        validate_rdf(graph)


def test_snapshot_rejects_multiple_missing_targets_and_inconsistent_links(catalogue):
    props, tree, reviewed = catalogue
    knowledge = build_knowledge(props, tree, known_exclusions=reviewed)
    snapshot = knowledge.snapshot("2015-05-24", item_ids=[1, 2])
    item = URIRef(f"{RR}item/1")
    graph = Graph().parse(data=snapshot.rdf, format="nt")
    graph.add((item, CATALOGUE.categoryAsOf, URIRef(f"{RR}cat/30")))
    with pytest.raises(ValueError, match="MaxCountConstraintComponent"):
        validate_snapshot(knowledge, replace(snapshot, rdf=graph.serialize(format="nt")))

    graph.set((item, CATALOGUE.categoryAsOf, URIRef(f"{RR}cat/999")))
    with pytest.raises(ValueError, match="ClassConstraintComponent"):
        validate_snapshot(knowledge, replace(snapshot, rdf=graph.serialize(format="nt")))

    graph.set((item, CATALOGUE.categoryAsOf, URIRef(f"{RR}cat/30")))
    validate_rdf(graph)  # Shape-valid, but the dated history says category 20.
    with pytest.raises(ValueError, match="dated property table"):
        validate_snapshot(knowledge, replace(snapshot, rdf=graph.serialize(format="nt")))


@pytest.mark.parametrize(("kind", "predicate", "value", "message"), [
    (CATALOGUE.AvailabilityObservation, CATALOGUE.recordedValue, Literal(2), "InConstraintComponent"),
    (CATALOGUE.CategoryObservation, CATALOGUE.recordedValue, URIRef(f"{RR}cat/999"), "ClassConstraintComponent"),
    (CATALOGUE.AvailabilityObservation, CATALOGUE.observedAt, Literal("bad date"), "DatatypeConstraintComponent"),
])
def test_shacl_validates_dated_observations(catalogue, kind, predicate, value, message):
    props, tree, reviewed = catalogue
    knowledge = build_knowledge(props, tree, known_exclusions=reviewed)
    taxonomy = [(URIRef(f"{RR}cat/{category}"), RDF.type, SKOS.Concept) for category in tree.categoryid]
    graph = _project_batch(knowledge.properties, taxonomy)
    validate = _load_shapes()
    _check_shapes(graph, validate, HISTORY_SHAPES, "Test observations")
    observation = next(graph.subjects(RDF.type, kind))
    graph.set((observation, predicate, value))
    with pytest.raises(ValueError, match=message):
        _check_shapes(graph, validate, HISTORY_SHAPES, "Test observations")


def _raw_catalogue(tmp_path, second_row="1000,1,available,0", tree="categoryid,parentid\n10,\n20,10\n"):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "category_tree.csv").write_text(tree)
    header = "timestamp,itemid,property,value\n"
    (raw / "item_properties_part1.csv").write_text(header + "1000,1,categoryid,10\n")
    (raw / "item_properties_part2.csv").write_text(header + second_row + "\n")
    return {"RAW": raw, "PROCESSED": tmp_path / "processed", "KAGGLE_HANDLE": "unused"}


@pytest.mark.parametrize(("row", "message"), [
    ("1000,1,categoryid,20", "Unexpected repeated property keys"),
    ("1000,1,categoryid,10", "Unexpected repeated property keys"),
    ("1000,1,available,2", "invalid raw category or availability value"),
    ("2000,1,categoryid,99", "unexpected category references"),
    ("1000,1,categoryid,4294967306", "outside int32 range"),
    (",1,100,2", "missing source property timestamp"),
    ("2026-01-01,1,available,1", "invalid value"),
    ("9223372036854775807,1,available,1", "invalid epoch-millisecond timestamp"),
    ("1000,,100,2", "source item identifier"),
])
def test_load_rejects_raw_violations_before_snapshot(tmp_path, row, message):
    cfg = _raw_catalogue(tmp_path, second_row=row)
    with pytest.raises(ValueError, match=message):
        load_knowledge(cfg)


@pytest.mark.parametrize(("tree", "message"), [
    ("categoryid,parentid\n10,\n10,20\n20,\n", "category IDs must be unique"),
    ("categoryid,parentid\n4294967306,\n", "invalid raw categoryid"),
    ("categoryid,parentid\n20,\n", "unexpected category references"),
])
def test_load_rejects_invalid_taxonomy_and_rechecks_full_history(tmp_path, tree, message):
    cfg = _raw_catalogue(tmp_path, second_row="2000,1,categoryid,20", tree=tree)
    with pytest.raises(ValueError, match=message):
        load_knowledge(cfg)


def test_batch_coverage_includes_history_later_than_snapshot(tmp_path):
    cfg = _raw_catalogue(tmp_path, second_row="2000,1,available,0")
    report = validate_knowledge(cfg, cutoff="1970-01-01T00:00:01", item_ids=[1, 2], batch_size=1)
    assert (report.categories, report.snapshot_items, report.snapshot_links) == (2, 1, 1)
    assert (report.category_observations, report.availability_observations) == (1, 1)
    assert (report.batches, report.excluded_observations) == (2, 0)
