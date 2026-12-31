"""Validate the hybrid catalogue without retaining historical RDF."""

from dataclasses import dataclass
from datetime import timezone
from importlib.resources import files
from time import perf_counter

from pyshacl import validate
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, SKOS

from recs.knowledge import RR, _check_category_cycles, _taxonomy_triples, _utc_cutoff, load_knowledge

CATALOGUE = Namespace(RR)
HISTORY_SHAPES = ("ObservationShape", "CategoryObservationShape", "AvailabilityObservationShape")
SNAPSHOT_SHAPES = ("CategoryShape", "ItemShape")


@dataclass(frozen=True)
class KnowledgeValidationReport:
    categories: int
    snapshot_items: int
    snapshot_links: int
    category_observations: int
    availability_observations: int
    excluded_observations: int
    batches: int
    load_seconds: float
    snapshot_seconds: float
    history_seconds: float


def _load_shapes():
    source = files("recs").joinpath("knowledge_shapes.ttl").read_text(encoding="utf-8")
    return Graph().parse(data=source, format="turtle")


def _check_shapes(graph, shapes, names, context):
    conforms, _, report = validate(
        graph, shacl_graph=shapes, inference="none", inplace=True, use_shapes=[RR + name for name in names]
    )
    if not conforms:
        raise ValueError(f"{context} failed SHACL validation:\n{report}")


def validate_rdf(graph):
    """Validate taxonomy and snapshot triples, including directed hierarchy cycles."""
    _check_shapes(graph, _load_shapes(), SNAPSHOT_SHAPES, "Knowledge graph")
    _check_category_cycles(graph.subject_objects(SKOS.broader))


def validate_snapshot(knowledge, snapshot):
    """Check graph constraints and agreement with the dated tables for the nominated items."""
    actual = Graph().parse(data=snapshot.rdf, format="nt")
    validate_rdf(actual)
    expected = knowledge._snapshot_items(_utc_cutoff(snapshot.cutoff), snapshot.items.index)
    if not snapshot.items.equals(expected):
        raise ValueError("Snapshot item states disagree with the dated property table at the cutoff.")
    reference = set(Graph().parse(data="".join(_taxonomy_triples(knowledge.taxonomy)), format="nt"))
    reference.update((URIRef(f"{RR}item/{item}"), RDF.type, CATALOGUE.Item) for item in expected.index)
    reference.update(
        (URIRef(f"{RR}item/{item}"), CATALOGUE.categoryAsOf, URIRef(f"{RR}cat/{category}"))
        for item, category in expected["categoryid"].dropna().items()
    )
    if set(actual) != reference:
        raise ValueError("Snapshot RDF disagrees with the taxonomy or dated property table at the cutoff.")


def _project_batch(rows, taxonomy_types):
    graph = Graph(bind_namespaces="none")
    for triple in taxonomy_types:
        graph.add(triple)
    dates = {stamp: Literal(stamp.to_pydatetime().replace(tzinfo=timezone.utc)) for stamp in rows["ts"].unique()}
    availability = {0: Literal(0), 1: Literal(1)}
    category_ids = rows.loc[rows["prop"].eq("categoryid"), "value"].unique()
    categories = {value: URIRef(f"{RR}cat/{value}") for value in category_ids}
    item_pred, date_pred, value_pred = CATALOGUE.observedItem, CATALOGUE.observedAt, CATALOGUE.recordedValue
    category_class, availability_class = CATALOGUE.CategoryObservation, CATALOGUE.AvailabilityObservation
    for number, (timestamp, item, prop, value) in enumerate(rows.itertuples(index=False, name=None)):
        node = BNode(str(number))
        category = prop == "categoryid"
        graph.add((node, RDF.type, category_class if category else availability_class))
        graph.add((node, item_pred, URIRef(f"{RR}item/{item}")))
        graph.add((node, date_pred, dates[timestamp]))
        graph.add((node, value_pred, categories[value] if category else availability[value]))
    return graph


def _validate_history(knowledge, batch_size):
    properties = knowledge.properties
    shapes = _load_shapes()
    taxonomy = Graph().parse(data="".join(_taxonomy_triples(knowledge.taxonomy)), format="nt")
    taxonomy_types = list(taxonomy.triples((None, RDF.type, SKOS.Concept)))
    categories = availability = batches = 0
    for start in range(0, len(properties), batch_size):
        rows = properties.iloc[start:start + batch_size]
        graph = _project_batch(rows, taxonomy_types)
        _check_shapes(graph, shapes, HISTORY_SHAPES, f"Dated observations {start + 1}–{start + len(rows)}")
        categories += sum(1 for _ in graph.subjects(RDF.type, CATALOGUE.CategoryObservation))
        availability += sum(1 for _ in graph.subjects(RDF.type, CATALOGUE.AvailabilityObservation))
        batches += 1
        del graph
    if categories != properties["prop"].eq("categoryid").sum() or categories + availability != len(properties):
        raise ValueError("SHACL projection did not cover the complete accepted dated property history.")
    return categories, availability, batches


def validate_knowledge(cfg, *, cutoff, item_ids, batch_size=25_000) -> KnowledgeValidationReport:
    """Validate original inputs, the nominated snapshot and all accepted property rows."""
    started = perf_counter()
    knowledge = load_knowledge(cfg)
    load_seconds = perf_counter() - started
    return validate_catalogue(
        knowledge, cutoff=cutoff, item_ids=item_ids, batch_size=batch_size, load_seconds=load_seconds
    )


def validate_catalogue(knowledge, *, cutoff, item_ids, batch_size=25_000, load_seconds=0.0) -> KnowledgeValidationReport:
    """Validate a verified catalogue without reading its source again."""
    if batch_size <= 0:
        raise ValueError("Observation batch size must be positive.")
    started = perf_counter()
    snapshot = knowledge.snapshot(cutoff, item_ids=item_ids)
    validate_snapshot(knowledge, snapshot)
    snapshot_checked = perf_counter()
    categories, availability, batches = _validate_history(knowledge, batch_size)
    return KnowledgeValidationReport(
        len(knowledge.taxonomy), len(snapshot.items), int(snapshot.items["categoryid"].count()),
        categories, availability, len(knowledge.excluded_observations), batches,
        load_seconds, snapshot_checked - started, perf_counter() - snapshot_checked,
    )
