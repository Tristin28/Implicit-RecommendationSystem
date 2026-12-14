# ADR: Monitoring and retraining policy

- **Status:** Proposed operational policy for RD2; supported by retrospective evidence, not yet deployed as an automated monitoring or retraining service and not independently approved by business stakeholders.
- **Date:** 2026-12-14
- **Scope:** ARI3217 — Reflective Diary 2, Task 5; Retailrocket implicit-feedback recommendation system.

## 1. Context and decision

The deployed recommender combines item-kNN with category context and popularity-based fallback. Its fitted product vocabulary, item relationships, popularity rankings and category information can become outdated as new interactions and products arrive and the catalogue is reorganised.

Monitoring category drift alone is insufficient: changes in the distribution of viewed categories do not necessarily correspond to changes in recommendation effectiveness. The monitoring plan must distinguish input changes from observed model performance and identify when refreshing the fitted model is warranted.

The proposed policy is to monitor weekly, raise separate input-drift and model-quality alerts, and refit the model every Monday using available historical data. Confirmed catalogue reclassification also triggers an additional refit, without waiting for the next scheduled run. Retraining produces a candidate; it does not automatically replace the registered champion.

This follows the original Task 14 notebook, Section 6, cell 28, which recommends weekly retraining, an alarm on known-target share and refitting after catalogue re-filing. The numerical alert thresholds below are project-level proposals informed by our own replay, not requirements imposed by the coursework or established commercial tolerances.

## 2. Monitoring statistics

| Statistic | Meaning and purpose |
|---|---|
| As-of-event PSI | Compares the proportions of product views across top-level categories with a fixed reference, using the category assignment available at each event. Detects changes in the measured category mix, including changes due to catalogue reclassification. |
| Frozen-category PSI | Performs the same comparison using item-to-category assignments fixed at the reference cutoff. Helps separate changes in browsing mix from changes in category assignments, for the views covered by that mapping. |
| Known-target coverage | Proportion of eligible evaluation visitor–target pairs whose target item exists in the fitted item-kNN vocabulary. Helps detect an ageing vocabulary. This does not measure whether those items were recommended, nor the entire hybrid candidate space. |
| Recall@20 | Mean of per-visitor proportions of eligible future target items retrieved within the 20 recommendation slots. Primary measure of offline recommendation effectiveness. |
| NDCG@20 | Complementary ranking-quality measure that rewards relevant recommendations placed higher in the list. Recall alone cannot detect a deterioration in ordering when the retrieved items are unchanged. |
| Supporting statistics | Category re-filing counts, event-based new-item share, view and cart counts, cart-to-view event ratio, coverage of both PSI calculations, and evaluation visitor and target counts. These provide context for interpreting alerts and identifying data-quality issues. |

Both PSI series use their own reference distribution: the equally weighted mean of the weekly known-root view distributions for the four weeks from 2015-06-08 inclusive to 2015-07-06 exclusive, with smoothing of `1e-6`. Frozen category assignments use the latest eligible snapshot at or before 2015-07-06. Views without a known taxonomy root are excluded from PSI, and the fraction of all views included is reported separately.

Each week is compared independently against its fixed reference. PSI does not measure the order of interactions or item co-occurrence patterns. The reference distributions are not reset automatically after retraining; changes to the reference must be deliberate, versioned and documented. A future deployment would establish equivalent reference distributions from data available before its monitoring period.

## 3. Experimental evidence

The historical replay compares models fitted once on 6 July 2015 with models refitted every Monday using all interactions strictly before the fitting cutoff. Both policies use identical weekly evaluation cohorts, seeds, histories, exclusions and targets. Cold cases remain included. The frozen policy retains all fitted model state but continues to receive the relevant request-time context for each week.

The original item-kNN replay was reproduced, and the comparison was extended to the hybrid recommender used in deployment. Eleven replay weeks were recorded, of which ten are complete. Policy decisions prioritise complete weeks; the final incomplete week is retained in the artifacts for reproducibility.

### 3.1 Input drift and early performance deterioration

| Week starting (2015) | As-of-event PSI | Frozen-category PSI | Frozen hybrid Recall@20 | Frozen known-target coverage |
|---|---:|---:|---:|---:|
| 6 July | 0.0329 | 0.0115 | 27.45% | 86.79% |
| 20 July | 0.0522 | 0.0410 | 22.82% | 81.73% |
| 3 August | 0.0371 | 0.0176 | 22.91% | 82.17% |
| 10 August | 0.1286 | 0.0207 | 23.08% | 81.97% |
| 7 September | 0.2510 | 0.0569 | 19.58% | 74.38% |

By the week beginning 20 July, frozen hybrid Recall@20 had declined by approximately 4.63 percentage points (16.86% relative to the first replay week), while as-of-event PSI remained only 0.0522. An as-of-event PSI alert at 0.10 would first have fired for the week beginning 10 August, three weekly periods later. Category PSI alone would therefore have missed the early deterioration under this proposed threshold.

As-of-event PSI reached 0.2510 in the final complete week, whereas frozen-category PSI reached only 0.0569. The incomplete final week produced maxima of 0.2554 and 0.0629 respectively. The week beginning 3 August contained 8,595 category re-filing records. The difference between the two PSI curves, alongside the re-filing counts, is consistent with catalogue reclassification contributing to the measured drift. However, the two series cover different subsets of views, so their difference is not a causal estimate of reclassification and does not prove that customer preferences were unchanged.

### 3.2 Known-target coverage and retraining effectiveness

| Period | Frozen hybrid Recall@20 | Weekly refitted hybrid Recall@20 | Frozen known-target coverage | Refitted known-target coverage |
|---|---:|---:|---:|---:|
| First replay week | 27.45% | 27.45% | 86.79% | 86.79% |
| All ten complete weeks | 23.13% | 26.88% | 81.51% | 89.29% |
| Last four complete weeks | 21.42% | 27.06% | 78.05% | 90.26% |
| Last four replay weeks (includes incomplete week) | 21.08% | 27.51% | 76.45% | 90.69% |

The summaries are unweighted means of the corresponding weekly values. Within a week, Recall@20 and NDCG@20 are mean visitor-level metrics, whereas known-target coverage is calculated over eligible visitor–target pairs.

Across the final four complete weeks, weekly refitting improved hybrid Recall@20 by 5.64 percentage points (26.34% relative to the frozen model) and mean NDCG@20 from 0.1185 to 0.1544. Refitting outperformed freezing in every replay week after their identical initial fit. The frozen item-kNN replay also reproduced the original notebook's reported final-four-week mean Recall@20 of 0.172, compared with 0.247 for weekly refitting, including the incomplete final week.

Pearson correlations across the ten complete weeks between frozen hybrid Recall@20 and the monitoring statistics were:

| Statistic | Pearson r |
|---|---:|
| As-of-event PSI | -0.745 |
| Frozen-category PSI | -0.821 |
| Frozen known-target coverage | +0.956 |

These are descriptive associations, recalculated from `weekly-combined.csv`. Known-target coverage had the strongest observed linear association with frozen hybrid performance. This supports monitoring coverage alongside PSI and recall, but does not demonstrate causation or establish predictive reliability outside the replay. The small number of weeks and shared temporal trends limit interpretation.

## 4. Monitoring frequency and alert thresholds

Use complete Monday–Sunday periods. At the end of each week, calculate input statistics from validated available logs. Calculate known-target coverage, Recall@20 and NDCG@20 after the corresponding evaluation outcomes are available. The latter metrics are delayed outcome-based measurements, not immediate request-time signals. Missing or incomplete data must be flagged as unavailable, not interpreted as zero or as a successful monitoring check.

Weekly monitoring matches the temporal resolution of the investigation. Monthly monitoring could miss deterioration for several weeks: the frozen hybrid lost 4.63 percentage points of recall between the first and third replay weeks. Daily monitoring might offer earlier warnings but has not been evaluated. Monitor catalogue updates separately when they become available, so confirmed re-filing does not need to wait until the weekly review.

| Signal | Proposed alert condition | Evidence and response |
|---|---|---|
| As-of-event PSI | `>= 0.10` | This is the lower reference level illustrated in the original notebook and is crossed on 10 August in the replay. Inspect the frozen-category PSI, re-filing records and coverage before attributing the drift to demand. A PSI alert alone is not proof of model degradation. |
| Frozen-category PSI | `>= 0.10` (same provisional drift-warning level) | Provides a warning of changes in browsing mix under the fixed mapping. It never crossed this level in the replay; its maximum in complete weeks was 0.0569. Its trend and coverage must still be inspected below the threshold. This level has not been validated as sensitive to browsing drift. |
| Known-target coverage | `< 0.85` (85%) | The frozen policy first fell below 85% in the week beginning 20 July (81.73%). All ten complete weekly-refit results remained above 85%, with a minimum of approximately 85.38%. Investigate vocabulary ageing and initiate a fresh candidate fit if new eligible data are available. |
| Hybrid Recall@20 | `< 0.25` (25%) | A provisional operational warning aligned numerically with the existing quality-gate minimum. The frozen hybrid first fell below it on 20 July (22.82%). Investigate and initiate a fresh candidate fit if new eligible data are available. This is not a weekly release gate: the weekly-refitted model also scored 24.36% that week, demonstrating that a warning does not necessarily mean refitting has failed. |
| NDCG@20 and supporting statistics | Review trends; no independent numerical threshold established | Review ranking deterioration, changes in the eligible-view coverage, cohort sizes and data quality alongside the primary alerts. The replay does not establish a justified independent NDCG@20 or data-coverage threshold. |

The thresholds are deliberately simple initial operating rules, selected retrospectively from the available evidence. They are not statistically optimised cutoffs or stakeholder-approved service guarantees. Threshold crossings are interpreted using unrounded values. An alert is raised when a valid complete-week measurement meets its condition, and the owner records the affected model version, data window, observed values and investigation outcome.

## 5. Retraining policy

The proposed retraining policy combines a weekly schedule with event- and performance-based triggers:

- **Scheduled:** Refit every Monday using the expanding history of eligible interactions strictly before the fitting cutoff, even if PSI is below its alert threshold. Retain the established model algorithm and configuration, including the 14-day popularity look-back and 0.25 history weight. Rebuild the fitted item-kNN, popularity and category-related inference state with permitted snapshots.
- **Catalogue re-filing:** Trigger a refit after any confirmed category reassignment, processing related changes as a validated catalogue update batch rather than fitting once per individual record. This preserves Section 6's recommendation to refit after re-filing. Check the taxonomy and affected category features before fitting. The replay does not quantify the benefit or cost of additional event-triggered refits.
- **Performance or vocabulary deterioration:** When a valid weekly Recall@20 or known-target coverage alert occurs, investigate promptly and initiate a new fit if eligible new data are available. If the scheduled weekly fit already incorporates those data, use that candidate rather than duplicating the fit. Do not repeatedly retrain on identical inputs merely because an alert persists.
- **Input drift without confirmed re-filing or performance deterioration:** Investigate the cause; continue the weekly schedule. PSI alone does not authorise an unscheduled model replacement.

If validation fails, required data are missing, or no eligible candidate can be produced, keep the current champion and escalate to the model owner. Record the reason and review the issue rather than changing the gate to obtain a pass.

Weekly retraining is preferred to retaining an unchanged fitted model because of the measured recall and coverage benefits. Daily and drift-only retraining were not compared; the proposed combined schedule is a starting point, not proof of the optimal cadence.

## 6. Candidate evaluation, promotion and rollback

Retraining, registration and promotion remain separate decisions. The monitoring warning of Recall@20 below 0.25 is evaluated on a changing weekly cohort; the existing production quality gate of Recall@20 at least 0.25 is evaluated on the frozen fingerprinted fortnight under the established evaluation protocol. The two serve different purposes and their results are not directly interchangeable.

For the current coursework release process, the candidate must pass data validation, temporal integrity and serving-parity checks and the existing quality gate, and satisfy the registration eligibility rules documented in `rd2-model-registration.md`. A passing candidate must be logged to the production MLflow experiment with a clean Git commit, data fingerprints, metrics and a ready model artifact. Review NDCG@20, segment performance and suitability for deployment as well as recall. Passing the gate is necessary, but not sufficient, for promotion.

The fixed coursework holdout runs from 2015-09-04 to 2015-09-18 03:00 exclusive. A candidate evaluated on this holdout must not be fitted on its evaluation interactions or other future information. The historical replay is separate from this release gate, and the replay's weekly fits are not registration candidates. The dataset ends on 18 September 2015; the weekly policy is a simulated future operational plan, not an instruction to incorporate the frozen holdout into current training.

In a future deployment, refits using interactions at or after the old holdout cutoff would require a separately defined, forward-in-time, fingerprinted evaluation window following the candidate's fitting cutoff. A documented holdout-refresh procedure and review of its acceptance criteria are prerequisites for this workflow. Preserve the existing coursework holdout and its gate; do not silently replace it or use its outcomes to tune the model. Until an honest evaluation is available, a future refit is a candidate only and must not be promoted under the current gate.

Only the project owner acting as ML engineer, or an explicitly authorised delegate in a future team, may assign the `champion` alias. Follow the established registry procedure: review the run and record the reason, previous and new versions and run IDs; move the alias; restart the API; verify `/ready`, a recommendation request and its recorded model version. If deployment fails or a regression warrants rollback, restore the previous eligible version, restart and verify again. Automated monitoring and CI must not move the alias. This restriction is an operational and CLI policy, not server-wide access control.

For future monitoring, attribute predictions and evaluation outcomes to the concrete model version and record its fitting cutoff. Where an alias changes midweek, retain version-specific results or explicitly identify the mixed period rather than attributing all outcomes to the new champion. The current offline replay approximates performance under controlled weekly request contexts; it does not demonstrate live attribution or a production feedback pipeline.

## 7. Limitations and conditions for review

- The replay uses recorded offline interactions, not an online A/B test. It cannot establish a causal effect on purchases or engagement.
- The 14-day look-back and 0.25 history weight were selected on the original August validation period and applied retrospectively to earlier replay weeks. The replay is not a fully prospective experiment.
- Only ten complete weeks are available. Observed trends, correlations and proposed thresholds may not generalise; validate them on later independent periods before treating them as established service targets.
- PSI monitors aggregate category proportions, not item co-occurrence drift. Its two series exclude unknown categories and cover different subsets of traffic. Known-target coverage measures item-kNN vocabulary membership, not complete hybrid candidate availability.
- Recorded property snapshot times are available, but the dataset does not provide production arrival times. Live monitoring would require checking actual arrival completeness and outcome availability before calculating metrics or reacting to alerts.
- Weekly refitting was compared against freezing; daily and drift-triggered strategies and the cost of extra refits were not evaluated. The proposed event-triggered extension remains unvalidated.
- This ADR specifies a policy. It does not claim that a scheduler, live drift alerting, continuous evaluation or automated retraining service has been implemented. Existing CI and registry checks remain unchanged.

Review the thresholds and cadence when independent monitoring data become available, when catalogue or business conditions change materially, or when alerts prove consistently uninformative. Record the evidence and reasons for any revision in an ADR. Do not tune against the frozen release holdout to justify policy changes.

## 8. Reproducibility and supporting evidence

- MLflow experiment: `retailrocket-investigations`.
- Run: `Task 5 - Weekly drift and model performance replay`.
- Run ID: `844d085be8c24ec2872ac7d024de8b0e`.
- Investigation Git commit: `b3e355aab05290443a42f722abe332689d575d76`; `git_dirty: false`.
- Verified production holdout SHA-256: `b8bd4e5b5fb7d7d5cbf1a6aa5cc5dd1f911f7d330bde17f009fa04be1ce57559`.
- Cleaned event-data SHA-256: `ac9928469f1aef132d5e09b9ae39653de3ef6b4d9c3b9e3c0a1abddf2bd07848` (columns `ts`, `visitor`, `ev`, `itemid`; rows strictly before `DATA_END`).
- Property SHA-256: `03767e2cdf8d3ee99fbf58051ae6a56ed3dfed293a0c0ab6c45bd2b3ba05289f` (all supplied cleaned availability and category snapshots; temporal restrictions are applied during calculation).
- Category taxonomy SHA-256: `4ac66e69a497bf0c6f32e681d2d422455ecdd2794d1eadf3832897a330bdc764` (entire taxonomy).

The MLflow run's artifacts include `weekly-combined.csv`, `weekly-replay-summary.csv`, `weekly-input-monitoring.csv`, `weekly-performance.csv`, `weekly-monitoring.pdf`, `weekly-monitoring.png`, `weekly-fitting-metadata.csv`, `weekly-evaluation-fingerprints.csv`, `metric-step-calendar.csv` and `investigation-metadata.json`. Local copies are generated in `data/task5-investigation/`; the run-specific MLflow artifacts are the preserved evidence. The combined figure aligns both PSI series, hybrid Recall@20 and known-target coverage on one calendar axis.

The numerical findings and proposed threshold comparisons above were checked using the uploaded `weekly-combined.csv` and `weekly-replay-summary.csv`. The configuration, Git lineage and fingerprints were checked against `investigation-metadata.json`. These checks verify the recorded results and their consistency, not a fresh execution of the training pipeline or an audit of every raw event.

Related sources and decisions:

- ARI3217 Reflective Diary, Entry 2, Task 5 and report requirements (drift figure, alert threshold, retraining trigger and alias authority).
- Original `14_implicit_recommendations.ipynb`, Section 6, cells 26–28; Section 8; Section 9, C5 and optional S3.
- [Weekly replay methodology](rd2-task5-weekly-replay.md).
- [Quality-gate ADR](../adr/0001-quality-gate.md).
- [Registration, promotion and rollback ADR](rd2-model-registration.md).
- [Task 4 evidence](../rd2-task4-evidence.md).
- [Thin experimental notebook](../../notebooks/thin_notebook.ipynb), RD2 Task 5.
