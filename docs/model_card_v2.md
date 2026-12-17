# Model Card — Retailrocket Recommender (Version 2)

- **Model:** Item-kNN with category context and popularity fallback
- **Registered model:** `retailrocket-recs/2`
- **Status:** Eligible alternative
- **Owner:** Tristin Bezzina (Project Developer)
- **Training run:** `cd89cdc85feb45dbbecfdfb9b1cab65a`
- **Git commit:** `8946577ebb2adeecb9c12e02db674e7edc9cdd50`
- **Peer review:** Pending

## 1. Intended use

Recommend relevant products within an online shop's 20 recommendation slots using the visitor's current product and available interaction history.

Intended for educational, non-commercial product recommendation. Not for identifying visitors, inferring sensitive characteristics or making consequential decisions about individuals.

Version 2 reproduces version 1's observed holdout performance.

## 2. Data

Retailrocket (CC BY-NC-SA 4.0) contains 2,755,641 cleaned interactions, dated product properties and a category taxonomy from one shop in 2015.

- Training: available history before 4 September 2015.
- Validation: 21 August–3 September 2015.
- Frozen holdout: 4 September–18 September 2015, 03:00 exclusive.
- Evaluation: 24,532 visitors and 56,202 eligible visitor–target pairs.

Visitor IDs are pseudonymised. Duplicate events are removed, and temporal joins prevent future property information leakage.

**Enriched event SHA-256:**
`31da07bd60f3089224b92c30f2d9ba9a554e7febf81c53b77fbd4b31669eb8f6`

**Holdout SHA-256:**
`b8bd4e5b5fb7d7d5cbf1a6aa5cc5dd1f911f7d330bde17f009fa04be1ce57559`

Additional fingerprints and parameters are recorded in the source training run.

## 3. Metrics

| Metric | Model | Popularity baseline |
|---|---:|---:|
| Recall@20 | 0.255888 | 0.011987 |
| NDCG@20 | 0.147593 | 0.005083 |

On average, the model retrieves 25.59% of each evaluated visitor's eligible future target products within its 20 recommendation slots, compared with 1.20% for the popularity baseline.

The Task 3 reference hybrid investigation estimated a 95% bootstrap interval of [0.250719, 0.260945] for Recall@20. No separate bootstrap was conducted for version 2.

The model passes the quality gate of Recall@20 ≥ 0.25. NDCG@20 measures ranking quality.

See `docs/adr/0001-quality-gate.md`.

## 4. Limitations

- Implicit feedback measures observed interactions, not explicit preferences. Exposure and logging bias may influence results.
- Approximately 71% of visitors produce only one event, limiting history-based personalisation.
- Cold products lack collaborative evidence. No slots are reserved for previously unseen items.
- Weekly property snapshots and missing category mappings limit category context; 23.8% of events lack an available category at event time.
- Visitors with over 200 distinct items are excluded from collaborative fitting. The original analysis identifies 118 such visitors accounting for approximately 23% of purchases. Their roles are unknown.
- One historical shop limits generalisability. Offline results do not establish causal improvements in sales or engagement.

## 5. Monitoring

Monitor complete weekly periods.

| Metric | Alert threshold |
|---|---|
| As-of-event PSI | ≥ 0.10 |
| Frozen-category PSI | ≥ 0.10 |
| Known-target coverage | Below 85% |
| Recall@20 | Below 25% |

Also review NDCG@20 trends.

A historical replay compared a model fitted once on 6 July 2015 with one refitted every Monday. Mean Recall@20 was 21.42% for the frozen model and 27.06% for the refitted model over the final four complete weeks. Performance degraded before substantial PSI drift, motivating complementary performance and coverage monitoring.

Refit every Monday as preventive maintenance. Weekly retraining is evidence-supported but not proven optimal.

Alerts prompt investigation, not automatic retraining. Additional refits require justification for intervening before the next scheduled fit. Candidates must pass validation and the quality gate on an uncontaminated evaluation holdout before promotion.

These are proposed policies, not automated services.

See `docs/decisions/rd2-monitoring-policy.md` and MLflow investigation `844d085be8c24ec2872ac7d024de8b0e`.

## 6. Rollback

Only the model owner or an authorised delegate may move the champion alias.

If version 2 is deployed and requires rollback, restore version 1, provided it remains eligible:

```bash
recs-registry alias champion 1
```

On the deployment VM:

```bash
docker compose restart api
curl http://localhost:8888/ready
```

Confirm `retailrocket-recs/1`, submit a recommendation and verify its version in PostgreSQL.

Alias changes require an API restart. Rollback from version 2 to version 1 was demonstrated on 13 December 2026. Identical observed scores establish technical rollback capability, not recovery from performance degradation.

See `docs/decisions/rd2-model-registration.md` and `docs/rd2-task4-evidence.md`.