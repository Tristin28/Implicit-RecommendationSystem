# ADR-0002 — Knowledge Layer Representation

- **Date:** 2026-12-30
- **Scope:** ARI3217 — Reflective Diary 3, Requirement 12

## Context

The Retailrocket recommender scores item-kNN candidates first. It fills any remaining slots with popular items from the seed's category, then from categories sharing its immediate parent, and finally with globally popular items. A cold seed can still provide category context if it has a recorded assignment, even when it has no interaction history from which to compute neighbours. The current ranking uses category context and popularity. Recorded availability is a separate catalogue fact and is used in the original notebook's optional new-item experiment.

I use four competency questions to define what the knowledge layer needs to represent.

| Question | Knowledge needed |
|---|---|
| Which category was item X in on date D? | The item's latest recorded category assignment at or before D. |
| Which categories sit under category C? | The direct and indirect descendants of C in the supplied taxonomy. |
| Which items share the seed's category or have categories sharing its immediate parent as of date D? | The seed's category and other item assignments at D, combined with direct parent relationships. The result distinguishes exact-category matches from items in sibling categories. |
| Which products in the seed's category were recorded as available on date D? | Category membership and availability resolved independently at D. The answer distinguishes recorded availability, recorded unavailability and missing observations. |

The original notebook supplies the first three questions. I introduced the fourth competency question to investigate how availability information could be used to filter out products recorded as unavailable, preventing them from occupying recommendation slots. This also requires distinguishing between unavailable products and products for which availability information is missing. Forward-in-time evaluation makes the cutoff material. The existing protocol fits on interactions strictly before each evaluation window and uses property records at or before the window's start for category context. Event-level enrichment uses each event's own timestamp. A later category assignment can expose information that the recommender would not have had when scoring the holdout.

## Alternatives considered

### Fully tabular representation

I considered a self-referencing category dimension with primary and foreign keys, alongside dated product-property rows. Recursive SQL can retrieve descendants, and joins can retrieve products in the same or sibling categories. Database constraints can enforce keys and valid references, with additional checks for cycles and other hierarchy rules. Category assignments and availability naturally fit dated rows and support historical lookups. This simpler approach could answer all four questions and reuse much of the existing implementation. The original notebook already demonstrates recursive SQL for category subtrees. I did not select it because I wanted the hierarchy to expose standardised semantic relationships that other RDF-capable systems could reuse directly.

### Fully RDF-based representation

I considered using RDF for both the taxonomy and the dated property history. SKOS makes hierarchy relationships explicit, SPARQL property paths support traversal, and RDF enables interoperability and the addition of entity or relationship types without necessarily restructuring the storage schema. The historical data would still need a temporal model, such as observation nodes linking an item, a property value and a timestamp. I did not select this approach because constructing and maintaining RDF observations for about 2.29 million cleaned property rows would largely duplicate information already represented in tables.

### Hybrid RDF and tabular representation

The taxonomy and selected item–category links form an RDF snapshot at an explicit cutoff. The complete dated category and availability histories remain tabular. This follows the original notebook's use of a SKOS graph with sampled item links alongside the dated property table. It supports semantic reuse of the hierarchy and keeps historical lookups close to their source data. The trade-off is that the RDF snapshot and tabular history must agree.

## Decision and rationale

I adopt the **hybrid RDF and tabular representation**. The tabular history is authoritative for dated observations, keyed by item identifier, property and timestamp. The RDF taxonomy represents categories as `skos:Concept` and direct child-to-parent relationships as `skos:broader`. I retain the notebook's identifier pattern of `cat/{categoryid}` and `item/{itemid}` under a stable namespace so the same source IDs identify the same entities across releases. Selected `rr:categoryAsOf` links are derived from the latest eligible category rows and published with the snapshot cutoff.

A relational representation alone is sufficient for the four competency questions. My reason for choosing the hybrid is the combination of standardised relationships, interoperability and extensibility for the taxonomy with straightforward historical storage and as-of queries for observations. The author supplied the split between RDF and tables. I adopted it for those reasons and used the fourth competency question to make the treatment of availability explicit. The decision preserves the existing recommendation algorithm and forward-in-time protocol. Any change in runtime or recommendation quality would require empirical evaluation.

## Stage 4 — CI and reproducible knowledge releases

The knowledge gate runs on every invocation of `make ci`, after linting, unit tests and data validation, and before the model gate. Running it unconditionally adds the full catalogue validation cost to each CI run. It avoids having to maintain a list of files and dependencies that could affect the knowledge layer. A successful knowledge check establishes catalogue validity. The separate model gate still requires Recall@20 of at least 0.25 on the frozen holdout.

The gate reconstructs the knowledge from Retailrocket version 2. It verifies the original bytes of the taxonomy and both property CSVs, including local copies, and uses the existing raw-data checks, cache comparison and exact exclusion policy. It loads the catalogue once and uses that object for all four competency questions, the complete SHACL history check in 25,000-row batches, and the release fingerprints. The July snapshot is a reproducible validation example. The release includes the complete taxonomy and accepted dated history at all available dates. Item-level RDF is constructed on demand at an explicit cutoff. The temporary RDF used to validate historical observations is discarded.

The release is reconstructed from the pinned source files and the tagged project revision. This avoids separate storage and maintenance for full constructed copies. Restoration depends on continued access to the exact upstream files or verified local copies. Missing inputs or a fingerprint mismatch cause verification to fail. The Git tag identifies the revision containing the manifest, dependency pins, validation rules, exclusion register and construction logic.

### Fingerprint format

- Original source files and the exact reviewed exclusion register use SHA-256 over their file bytes.
- Component fingerprints reuse `frame_sha256` over UTF-8 CSV with a header, LF endings and no dataframe index. Columns are `categoryid,parentid` for the taxonomy, `ts,itemid,prop,value` for accepted observations, and the same observation columns followed by `reason` for applied exclusions.
- Taxonomy rows sort by numeric category ID. Observation rows sort by numeric timestamp, numeric item ID and lexical property. Timestamps are exact UTC epoch milliseconds, written as decimal integers. Identifiers and property values are decimal integers, missing parent IDs are empty CSV fields, and property names and reasons retain their text. Missing observation fields and repeated keys are rejected before hashing.
- The release digest hashes compact UTF-8 JSON with sorted keys and without the digest field itself. The manifest binds the source and component hashes, the reviewed register, counts and validation outcomes. Wall-clock timings and peak resident memory belong in the separate run report so the manifest is reproducible.

### Preparing and verifying the first release

Install the project's pinned requirements with `make install`, then run from the repository root. Supplying local originals under `data/raw/retailrocket/` also works if their bytes match the source pins.

```sh
# Prepare to a new path. This command refuses to overwrite an existing manifest.
python -m recs.knowledge_release prepare /tmp/kg-v1.0-candidate.json --release kg-v1.0
cmp /tmp/kg-v1.0-candidate.json knowledge/releases/kg-v1.0.json

# Verify the checked manifest and retain the evidence outside the release.
python -m recs.knowledge_release verify knowledge/releases/kg-v1.0.json --report data/kg-v1.0-verification.json
```

After review and explicit release approval, commit the reviewed files and use `git tag -a kg-v1.0 <reviewed-commit> -m "Validated Retailrocket knowledge release kg-v1.0"` to identify that revision. Verification from such a revision must use its recorded manifest and dependency pins.

## Stage 5 — Simulated taxonomy changes and restoration

I keep Retailrocket v2 and the first release immutable. For the second release I record a single simulated parent reassignment in a CSV alongside its manifest. The row identifies the category, its expected original parent and its proposed parent. The loader checks the original parent and applies the change to a copy after verifying the original files and before constructing the catalogue. Category 342 moves from parent 500 to parent 986. This is a controlled simulation using an undated taxonomy. It makes no claim about how Retailrocket historically classified the category.

I selected category 342 because it exercises the parent fallback on the frozen holdout while preserving the original four competency answers. In the 14-day popularity window, the same-category top five are identical, and the original and corrected parent lists share 18 of their top 30 products. Category 342 covers 31 of 1,287 cold-seed visitors and 30 distinct seeds. This evidence measures candidate exposure. Recommendation quality requires a separate evaluation.

I distinguish checking a proposal, preparing a manifest after successful validation and verifying an existing release. The faulty branch commit used proposal validation and failed on the reference to parent 999999. CI on the corrected commit requires the `kg-v1.1` manifest. The manifest binds the exact change file bytes with SHA-256 and records the resulting taxonomy, dated history and exclusions. Verification fails if required files are missing or if the reconstructed evidence differs. The existing model gate still trains from the original taxonomy and validates the existing model threshold. [Faulty proposal CI run](https://github.com/Tristin28/Implicit-RecommendationSystem/actions/runs/53280834578)

The versioned change file avoids storing or maintaining a second complete taxonomy or property history. Each restoration still requires the exact source inputs and a full validation run. Snapshots reconstruct item-level RDF on demand from the selected version and cutoff. There is no separate persistent embedding index to synchronise.

### Preparing and restoring knowledge releases

Run these commands from the repository root with the pinned dependencies installed. The manifest generated by `prepare` must be a new file beside its taxonomy change. Choose unused report paths if retaining the outputs separately.

```sh
python -m recs.knowledge_release check-proposal --release kg-v1.1 \
  --taxonomy-change knowledge/releases/kg-v1.1-taxonomy.csv
python -m recs.knowledge_release prepare knowledge/releases/kg-v1.1-candidate.json \
  --release kg-v1.1 --taxonomy-change knowledge/releases/kg-v1.1-taxonomy.csv
cmp knowledge/releases/kg-v1.1-candidate.json knowledge/releases/kg-v1.1.json

python -m recs.knowledge_release verify knowledge/releases/kg-v1.0.json --inspect-category 342
python -m recs.knowledge_release verify knowledge/releases/kg-v1.1.json --inspect-category 342
```

Selecting the first manifest restores parent 500 and the original release fingerprint. Selecting the second reconstructs parent 986. Both commands work on the same application revision and leave its source files and manifests in place. The Stage 5 comparison is a preliminary restoration experiment. A rollback after publication of `kg-v1.1` requires separate evidence.

## Consequences and review conditions

- Build each RDF snapshot from the matching taxonomy and property data using an explicit cutoff. Check that the selected item links agree with the table at that cutoff so a later reclassification cannot leak into an earlier evaluation.
- Validate the hierarchy and graph links, as well as the integrity of the historical rows. The notebook's SHACL demonstration checks sampled links after category lookup, so source-row checks must cover the history separately.
- Version the taxonomy, property history, exact exclusion register and graph construction rules together. Verify component fingerprints on restore and record the cutoff used for any derived snapshot.
- Preserve missing categories and missing availability as unknown. Report references to categories absent from the source taxonomy without inventing parent links. Retailrocket supplies one undated taxonomy and weekly property observations, so the data supports historical lookups on recorded assignments without establishing historical taxonomy versions or live stock.

## Supporting evidence

Cell numbers are one-based notebook positions counting both Markdown and code cells.

- Original Task 14 notebook, `notebooks/14_implicit_recommendations.ipynb`, Part A §1, cells 4–7. Dataset constraints, 2,291,853 retained property rows and the as-of rule.
- Original Task 14 notebook, Part B §4, cells 16–21. Supplied competency questions, the SKOS/SHACL demonstration, category back-off and the optional new-item experiment. Part B §5, cells 22–24, demonstrates leakage from using final property values.
- Original Task 14 notebook, Part C §7, cells 29–32. Recursive DuckDB closure and the independent golden-set calculation. Part C §9, cell 34, specifies E1 versioning, validation and the cold-seed comparison.
- [Thin notebook — RD3 competency questions investigation](../../notebooks/thin_notebook.ipynb)
- [Existing training cutoffs](../../src/recs/train.py) and [request-time fallback](../../src/recs/serve.py)
