"""Reproduce the candidate-list investigation for a simulated taxonomy change."""

from recs.category import category_lookups, category_tops
from recs.knowledge import apply_taxonomy_change
from recs.window import make_window, verify_holdout


def taxonomy_reassignment_evidence(events, properties, taxonomy, change, *, category, pop_days, cfg):
    """Compare fallback candidates on the frozen holdout without fitting or scoring a model."""
    cutoff = cfg["TEST_START"]
    window = make_window(
        events.loc[events.ts < cutoff],
        events.loc[events.ts.between(cutoff, cfg["DATA_END"], inclusive="left")],
        "test",
    )
    holdout = verify_holdout(window, cfg["HOLDOUT_SHA256"])
    revised = apply_taxonomy_change(taxonomy, change)
    cold = window.vis.loc[window.vis.seed_cold]
    evidence = {"holdout_sha256": holdout, "cold_seed_visitors": len(cold)}
    for label, tree in (("original", taxonomy), ("corrected", revised)):
        parents, _ = category_lookups(tree)
        tops, categories = category_tops(
            window, cutoff, cutoff, props=properties, parent=parents, pop_days=pop_days, cfg=cfg,
        )
        parent = int(parents.at[category])
        evidence[label] = {
            "parentid": parent,
            "same_category_top_five": tops["cat"].loc[tops["cat"].cat.eq(category), "itemid"].head().tolist(),
            "parent_top_thirty": tops["par"].loc[tops["par"].par.eq(parent), "itemid"].tolist(),
        }
    affected = cold.loc[cold.seed.map(categories).eq(category)]
    evidence["visitors_in_category"] = len(affected)
    evidence["distinct_seeds_in_category"] = affected.seed.nunique()
    evidence["parent_top_thirty_overlap"] = len(
        set(evidence["original"]["parent_top_thirty"]) & set(evidence["corrected"]["parent_top_thirty"])
    )
    return evidence
