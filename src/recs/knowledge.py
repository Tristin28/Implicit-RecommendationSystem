"""Build cutoff-specific RDF snapshots from Retailrocket catalogue observations."""

from csv import reader
from dataclasses import dataclass
from importlib.resources import files
from io import BytesIO

import networkx as nx
import pandas as pd

from recs.data import load_category_tree, load_properties
from recs.properties import asof

RR = "https://example.org/retailrocket/"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
SKOS = "http://www.w3.org/2004/02/skos/core#"
OBSERVATION = ["ts", "itemid", "prop", "value"]
PROPERTY_NAMES = ("categoryid", "available")


@dataclass(frozen=True)
class KnowledgeSnapshot:
    cutoff: pd.Timestamp
    items: pd.DataFrame
    rdf: str  # RDF 1.1 N-Triples


@dataclass(frozen=True)
class CatalogueKnowledge:
    """Keep accepted observations and the separate exclusion history together."""

    taxonomy: pd.DataFrame
    properties: pd.DataFrame
    excluded_observations: pd.DataFrame

    def _categories_at(self, cutoff, item_ids=None):
        # Excluded rows participate in temporal selection, but cannot supply a link.
        # This prevents an invalid latest assignment from reviving an earlier one.
        history = self.properties.loc[self.properties["prop"].eq("categoryid")]
        excluded = self.excluded_observations[OBSERVATION]
        if item_ids is not None:
            history = history.loc[history["itemid"].isin(item_ids)]
            excluded = excluded.loc[excluded["itemid"].isin(item_ids)]
        history = pd.concat([history, excluded], ignore_index=True).sort_values("ts", kind="stable")
        observed = asof("categoryid", cutoff, props=history).astype("Int32")
        return observed, observed.where(observed.isin(self.taxonomy["categoryid"]))

    def _availability_at(self, cutoff, item_ids):
        eligible = self.properties["prop"].eq("available") & self.properties["itemid"].isin(item_ids)
        history = self.properties.loc[eligible].sort_values("ts", kind="stable")
        return asof("available", cutoff, props=history).astype("Int8")

    def category_at(self, item_id, cutoff) -> tuple[int | None, str]:
        """Return the resolved category ID and observation status for one item."""
        observed, resolved = self._categories_at(_utc_cutoff(cutoff), [item_id])
        if item_id not in observed.index:
            return None, "no_observation"
        category = resolved.at[item_id]
        if pd.isna(category):
            return None, "unresolved"
        return int(category), "resolved"

    def descendants(self, category_id) -> tuple[int, ...]:
        """Return all strict descendants through the RDF category hierarchy."""
        return self._taxonomy_query(
            category_id,
            """SELECT DISTINCT ?match WHERE {
                ?match skos:broader+ ?category .
                FILTER (?match != ?category)
            }""",
        )

    def related_products(self, seed, cutoff) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return same-category and sibling-category item IDs, excluding the seed."""
        _, categories = self._categories_at(_utc_cutoff(cutoff))
        category = categories.get(seed)
        if pd.isna(category):
            return (), ()
        siblings = self._taxonomy_query(
            int(category),
            """SELECT DISTINCT ?match WHERE {
                ?category skos:broader ?parent .
                ?match skos:broader ?parent .
                FILTER (?match != ?category)
            }""",
        )
        same = categories.index[categories.eq(category)].drop(seed)
        return tuple(map(int, same)), tuple(map(int, categories.index[categories.isin(siblings)]))

    def category_availability(self, seed, cutoff) -> dict[str, tuple[int, ...]]:
        """Group items in the seed's category, including the seed, by recorded availability."""
        cutoff = _utc_cutoff(cutoff)
        _, categories = self._categories_at(cutoff)
        category = categories.get(seed)
        if pd.isna(category):
            return {"available": (), "unavailable": (), "unknown": ()}
        members = categories.index[categories.eq(category)]
        availability = self._availability_at(cutoff, members).reindex(members)
        return {
            "available": tuple(map(int, members[availability.eq(1)])),
            "unavailable": tuple(map(int, members[availability.eq(0)])),
            "unknown": tuple(map(int, members[availability.isna()])),
        }

    def _taxonomy_query(self, category_id, query):
        from rdflib import Graph, URIRef

        graph = Graph().parse(data="".join(_taxonomy_triples(self.taxonomy)), format="nt")
        rows = graph.query(query, initNs={"skos": SKOS}, initBindings={"category": URIRef(f"{RR}cat/{category_id}")})
        return tuple(sorted(int(str(match).removeprefix(f"{RR}cat/")) for (match,) in rows))

    def snapshot(self, cutoff, *, item_ids) -> KnowledgeSnapshot:
        """Include nominated items with at least one catalogue observation by the cutoff."""
        cutoff = _utc_cutoff(cutoff)
        items = self._snapshot_items(cutoff, pd.Index(item_ids))
        return KnowledgeSnapshot(cutoff, items, _snapshot_rdf(self.taxonomy, items))

    def _snapshot_items(self, cutoff, requested):
        """Resolve the nominated item states without building RDF."""
        observed_category, resolved_category = self._categories_at(cutoff, requested)
        availability = self._availability_at(cutoff, requested)
        items = pd.DataFrame(index=observed_category.index.union(availability.index).rename("itemid"))
        items["categoryid"] = resolved_category.reindex(items.index)
        items["category_status"] = "no_observation"
        items.loc[observed_category.index, "category_status"] = "unresolved"
        items.loc[items["categoryid"].notna(), "category_status"] = "resolved"
        items["available"] = availability.reindex(items.index)
        return items


def _utc_cutoff(cutoff):
    cutoff = pd.Timestamp(cutoff)
    if pd.isna(cutoff):
        raise ValueError("A valid snapshot cutoff is required.")
    if cutoff.tzinfo is not None:
        return cutoff.tz_convert("UTC").tz_localize(None)
    return cutoff


def _taxonomy_triples(taxonomy):
    yield from (
        f"<{RR}cat/{category}> <{RDF_TYPE}> <{SKOS}Concept> .\n"
        for category in taxonomy["categoryid"]
    )
    yield from (
        f"<{RR}cat/{category}> <{SKOS}broader> <{RR}cat/{int(parent)}> .\n"
        for category, parent in taxonomy.dropna(subset=["parentid"]).itertuples(index=False, name=None)
    )


def _snapshot_rdf(taxonomy, items):
    triples = list(_taxonomy_triples(taxonomy))
    triples.extend(f"<{RR}item/{item}> <{RDF_TYPE}> <{RR}Item> .\n" for item in items.index)
    triples.extend(
        f"<{RR}item/{item}> <{RR}categoryAsOf> <{RR}cat/{category}> .\n"
        for item, category in items["categoryid"].dropna().items()
    )
    return "".join(triples)


def _check_category_cycles(edges):
    if not nx.is_directed_acyclic_graph(nx.DiGraph(edges)):
        raise ValueError("Unexpected cycle in the category taxonomy.")


def build_knowledge(properties, taxonomy, *, known_exclusions) -> CatalogueKnowledge:
    """Construct from loaded frames, accepting only individually identified exclusions."""
    taxonomy = taxonomy[["categoryid", "parentid"]].copy()
    categories = taxonomy["categoryid"]
    if categories.isna().any() or categories.duplicated().any() or not pd.api.types.is_integer_dtype(categories):
        raise ValueError("Taxonomy category IDs must be unique integers.")
    edges = taxonomy.dropna(subset=["parentid"])
    missing_parents = edges.loc[~edges["parentid"].isin(categories)]
    if not missing_parents.empty:
        raise ValueError(
            "Unexpected taxonomy parent reference outside the category collection: "
            f"{missing_parents.head().to_dict('records')}"
        )
    _check_category_cycles(edges.itertuples(index=False, name=None))

    properties = properties[OBSERVATION]
    if properties.isna().any().any() or not pd.api.types.is_datetime64_any_dtype(properties["ts"]):
        raise ValueError("Property observations require non-null fields and datetime timestamps.")
    if not pd.api.types.is_integer_dtype(properties["itemid"]) or not pd.api.types.is_integer_dtype(properties["value"]):
        raise ValueError("Item identifiers and property values must be integers.")
    if not properties["prop"].isin(PROPERTY_NAMES).all():
        raise ValueError("Expected only category and availability observations.")
    duplicate = properties.duplicated(OBSERVATION[:-1], keep=False)
    if duplicate.any():
        raise ValueError(f"Unexpected repeated property keys: {properties.loc[duplicate].head().to_dict('records')}")
    availability = properties["prop"].eq("available")
    if not properties.loc[availability, "value"].isin([0, 1]).all():
        raise ValueError("Unexpected recorded availability outside 0 and 1.")

    invalid = properties["prop"].eq("categoryid") & ~properties["value"].isin(categories)
    excluded = properties.loc[invalid].merge(
        known_exclusions[[*OBSERVATION, "reason"]], on=OBSERVATION, how="left", validate="one_to_one"
    )
    unexpected = excluded.loc[excluded["reason"].isna(), OBSERVATION]
    if not unexpected.empty:
        raise ValueError(
            f"{len(unexpected)} unexpected category references outside the taxonomy: "
            f"{unexpected.head().to_dict('records')}"
        )
    return CatalogueKnowledge(taxonomy, properties.loc[~invalid].copy(), excluded)


def read_exclusion_register() -> bytes:
    """Return the packaged register of exact Retailrocket v2 exclusions."""
    return files("recs").joinpath("retailrocket_category_exclusions.csv").read_bytes()


def apply_taxonomy_change(taxonomy, change: bytes) -> pd.DataFrame:
    """Apply one simulated parent reassignment to a copy of the source taxonomy."""
    header = ["categoryid", "expected_parentid", "new_parentid"]
    rows = list(reader(change.decode("utf-8").splitlines(), strict=True))
    if len(rows) != 2 or rows[0] != header or len(rows[1]) != len(header):
        raise ValueError(f"Taxonomy change must contain {','.join(header)} and exactly one row.")
    if any(not field.isascii() or not field.isdecimal() or int(field) > 2**31 - 1 for field in rows[1]):
        raise ValueError("Taxonomy change identifiers must be nonnegative int32 values.")
    category, expected_parent, new_parent = map(int, rows[1])
    match = taxonomy["categoryid"].eq(category)
    parents = taxonomy.loc[match, "parentid"]
    if len(parents) != 1:
        raise ValueError(f"Taxonomy change requires exactly one row for category {category}.")
    current = parents.iloc[0]
    if pd.isna(current) or current != expected_parent:
        raise ValueError(f"Category {category} expected original parent {expected_parent}, found {current}.")
    changed = taxonomy.copy()
    changed.loc[match, "parentid"] = new_parent
    return changed


def load_knowledge(cfg, *, exclusion_register=None, require_all_reviewed=False, taxonomy_change=None) -> CatalogueKnowledge:
    """Load the Retailrocket knowledge inputs, verifying any reused property cache against the source CSVs."""
    properties, _ = load_properties(
        {**cfg, "KEEP_PROPERTIES": list(PROPERTY_NAMES)}, verify_cache=True, validate_source=True
    )
    taxonomy = load_category_tree(cfg, validate_source=True)
    if taxonomy_change is not None:
        taxonomy = apply_taxonomy_change(taxonomy, taxonomy_change)
    if exclusion_register is None:
        exclusion_register = read_exclusion_register()
    exclusions = pd.read_csv(BytesIO(exclusion_register), parse_dates=["ts"])
    knowledge = build_knowledge(properties, taxonomy, known_exclusions=exclusions)
    if require_all_reviewed and len(knowledge.excluded_observations) != len(exclusions):
        raise ValueError("The catalogue did not apply every exact observation in the reviewed exclusion register.")
    return knowledge
