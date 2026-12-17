# ADR-0001 — Quality Gate Metric and Threshold

- **Status:** Accepted for the project (proposed business policy; not stakeholder-approved)
- **Date:** 2026-12-13

## Context

The recommendation system aims to increase the proportion of relevant products presented to visitors within the 20 available recommendation slots. The original task notebook (Core Task C4) requires the CI pipeline to gate on Recall@20 against the fingerprinted test fortnight, but does not prescribe a minimum acceptable score.

A quality gate is required to prevent future model releases from substantially degrading the retrieval performance already achieved by the item-kNN + category context model.

## Decision

Use Recall@20 as the primary quality gate metric, with a minimum threshold of **0.25**. A candidate model passes the quality gate if its mean visitor-level Recall@20 on the verified frozen holdout is at least 0.25. NDCG@20 remains a complementary evaluation metric but does not independently block a release.

## Rationale and experimental evidence

### Metric selection

Recall@20 directly measures the proportion of relevant target products retrieved within the 20 recommendation slots, whereas NDCG@20 additionally rewards higher ranking positions. Retrieval coverage is prioritised in accordance with our interpretation of the business objective and the explicit C4 requirement.

To investigate this trade-off, the hybrid model's recommendation rankings were reversed for each visitor without changing the recommended products.

| Metric | Original ranking | Reversed ranking |
|---|---:|---:|
| Recall@20 | 0.255888 | 0.255888 |
| NDCG@20 | 0.147593 | 0.079975 |

Recall@20 remained unchanged, while NDCG@20 decreased by approximately 45.81%. This demonstrates that the selected gate cannot detect ranking deterioration when retrieval coverage remains unchanged. NDCG@20 is therefore retained to identify such changes.

### Threshold selection

The popularity-based strategy is used as the baseline because it is the simplest existing recommendation approach and provides a reference for assessing the predictive value of the hybrid model.

Both approaches were evaluated on the same frozen holdout (4–18 September 2015), containing 24,532 scored visitors and 56,202 target items. The 95% percentile bootstrap intervals were estimated using 10,000 paired visitor-level resamples with replacement and seed 3217.

| Metric | Popularity baseline (95% CI) | Production hybrid (95% CI) |
|---|---|---|
| Recall@20 | 0.011987 [0.010812, 0.013221] | 0.255888 [0.250719, 0.260945] |
| NDCG@20 | 0.005083 [0.004596, 0.005601] | 0.147593 [0.144219, 0.150895] |

A threshold of 0.25 is proposed as a performance preservation policy, requiring future releases to retain most of the retrieval coverage already achieved. It permits a reduction of approximately 0.59 percentage points from the reference hybrid model's Recall@20.

The hybrid model's Recall@20 confidence interval lies entirely above 0.25, supporting the feasibility of the proposed minimum under current evaluation conditions. The interval does not independently determine the threshold or guarantee future performance.

No explicit commercial minimum or acceptable regression tolerance is specified in the task. The numerical threshold is therefore informed by the current model's performance and represents a proposed acceptance policy, rather than an independently established business requirement. The broader objective remains to improve retrieval coverage beyond this minimum.

## Consequences and review conditions

- The threshold remains fixed across subsequent releases evaluated on the same holdout; it must not be lowered merely to accommodate a failing model.
- If a candidate fails, investigate the cause and, where justified, retrain on a training window selected before scoring. Do not tune the model against the frozen holdout to make it pass.
- Monitor NDCG@20 alongside Recall@20 because the recall-based gate cannot detect ranking deterioration alone.
- Significant changes in visitor behaviour, business requirements or holdout representativeness may warrant a documented reassessment. Any refreshed holdout must be fingerprinted and kept separate from training data.
- Offline recall does not establish a causal improvement in sales or engagement.

## Supporting evidence

- Original task notebook: `14_implicit_recommendations.ipynb`, Sections 8–9 and Core Tasks C2/C4.
- [Thin notebook — Gate Metric Selection and Statistical Evaluation](../../notebooks/thin_notebook.ipynb)
- [Quality gate configuration](../../config/config.yaml)
- Frozen holdout SHA-256: `b8bd4e5b5fb7d7d5cbf1a6aa5cc5dd1f911f7d330bde17f009fa04be1ce57559`
- Task 3 experimental investigation commit: `7b0a3ed836b3a2cefadf02d94965fb710b28c05e`
- Task 3 MLflow run ID: `b535a0952aa64c4897a8525bb5ff14e5`
- Tracked investigation Git commit: `49d9b076f21d797cd78539fd1a8b9a851c95a766`