# RD2 Task 4 — MLflow tracking, registration and rollback evidence

## 1. Context

This document records the observed results of RD2 Task 4. The rationale for the alternative fitting window was documented before its evaluation in [the training-window decision](decisions/rd2-task4-stage5-training-window.md). The registration and deployment policy is documented in [the model registration decision](decisions/rd2-model-registration.md).

All production runs use the same frozen evaluation holdout and Recall@20 quality gate (threshold: 0.25). The alternative run restricts model fitting, not the evaluation cohort or visitor histories.

## 2. Production training runs

MLflow experiment: `retailrocket-recs` (experiment ID `1`).

| Run | Fitting window | Recall@20 | NDCG@20 | Gate | Registered version |
| --- | --- | ---: | ---: | --- | --- |
| 1 — Original model | Full history | 0.255888181689059 | 0.14759347974632234 | Pass | 1 |
| 2 — Reproducibility check | Full history | 0.255888181689059 | 0.14759347974632234 | Pass | 2 |
| 3 — Alternative window | From 2015-07-06 | 0.2447077910510137 | 0.1353680836951022 | Fail | Not registered |

All three runs finished successfully and reported 1,000/1,000 exact batch-to-request parity matches. A finished training run does not necessarily pass the quality gate.

### Run identifiers and lineage

| Run | MLflow run ID | Git commit |
| --- | --- | --- |
| 1 | `88f164a4904a477e8d9ace70db64992d` | `9741f721f8cffb64e41159728db4fc1285add786` |
| 2 | `cd89cdc85feb45dbbecfdfb9b1cab65a` | `8946577ebb2adeecb9c12e02db674e7edc9cdd50` |
| 3 | `447e515ac41f466785c542beadf48472` | Pending transcription from the run's `git_commit` tag |

All three runs recorded `git_dirty: false`.

| Run | Logged model URI |
| --- | --- |
| 1 | `models:/m-cb04767df3094118a031abff52825fca` |
| 2 | `models:/m-19eb77e24148438f90f1d8de724aa423` |
| 3 | `models:/m-3f9dea97362f438a9987669d8d37d132` |

The common frozen holdout SHA-256 is:

```text
b8bd4e5b5fb7d7d5cbf1a6aa5cc5dd1f911f7d330bde17f009fa04be1ce57559
```

The verified full-history enriched event-data fingerprint for Runs 1 and 2 is:

```text
31da07bd60f3089224b92c30f2d9ba9a554e7febf81c53b77fbd4b31669eb8f6
```

Run 3 additionally records phase-specific fitting fingerprints and row counts; their exact values should be taken from MLflow if reported. The shorter window does not imply a change to the full input-data fingerprint.

Run links (accessible when the local MLflow connection/SSH tunnel is available):

- [Run 1](http://localhost:5000/#/experiments/1/runs/88f164a4904a477e8d9ace70db64992d)
- [Run 2](http://localhost:5000/#/experiments/1/runs/cd89cdc85feb45dbbecfdfb9b1cab65a)
- [Run 3](http://localhost:5000/#/experiments/1/runs/447e515ac41f466785c542beadf48472)

## 3. Alternative fitting-window outcome

The predefined alternative final fitting window was 2015-07-06 inclusive to 2015-09-04 exclusive (60 days). Validation fitting ended on 2015-08-21 exclusive. Both phases used the same alternative start date.

Compared with the full-history model, Recall@20 decreased by 0.011180 (approximately 1.118 percentage points, or 4.37% relative). NDCG@20 decreased by 0.012225 (approximately 8.28% relative). The selected popularity window (14 days) and history weight (0.25) were unchanged.

The shorter window did not meet the established gate. The result is consistent with the loss of useful historical interaction evidence outweighing the benefit of recency in this experiment, but it does not isolate the effect of individual model components. The model was retained as a logged MLflow model but excluded from the registry. The threshold was not lowered and the start date was not adjusted to obtain a pass.

## 4. Registry and deployment evidence

Registered model: `retailrocket-recs`.

| Version | Source run | Registry status | Gate | Final alias |
| --- | --- | --- | --- | --- |
| 1 | `88f164a4904a477e8d9ace70db64992d` | READY | Pass | `champion` |
| 2 | `cd89cdc85feb45dbbecfdfb9b1cab65a` | READY | Pass | None |

The live Docker build succeeded. The API retrieved the champion model from MLflow and returned HTTP 200 from `/health` and `/ready`. A live recommendation request returned 20 items and `model_version: retailrocket-recs/1`.

The following prediction records were observed in the `recs` PostgreSQL database:

| Prediction ID | Seed | Recorded model version |
| ---: | ---: | --- |
| 10805 | 319602 | `task14-20261118T200340777500Z` |
| 10806 | 86962 | `retailrocket-recs/1` |
| 10807 | 86962 | `retailrocket-recs/1` |

The older record identifies a local model artefact; the newer records identify a concrete registered model version. The registered version can be traced to its MLflow run, Git commit, parameters, metrics and data fingerprints.

## 5. Demonstrated promotion and rollback

The following sequence was verified on 2026-12-13 using the registry CLI and the running API:

| Step | Operation | Champion alias | Version reported by `/ready` |
| --- | --- | ---: | --- |
| 1 | Initial deployment | 1 | `retailrocket-recs/1` |
| 2 | `recs-registry alias champion 2` (before API restart) | 2 | `retailrocket-recs/1` |
| 3 | `docker compose restart api` | 2 | `retailrocket-recs/2` |
| 4 | `recs-registry alias champion 1`, then restart API | 1 | `retailrocket-recs/1` |

No model retraining, image rebuild or manual artefact transfer was required for promotion or rollback. The running API retains its loaded model until restart. A single-container restart can temporarily interrupt service; this demonstration does not establish zero-downtime deployment.

Both registered versions reproduce the same observed evaluation metrics, so the demonstration establishes technical rollback rather than recovery from degraded model performance. Version 2 was verified through `/ready`; a version 2 prediction row in PostgreSQL has not been captured in the supplied evidence.

## 6. Supporting investigation runs

The notebook investigations were recorded separately in `retailrocket-investigations` (experiment ID `2`). They are not registered deployment candidates.

| Investigation | MLflow run ID | Git commit |
| --- | --- | --- |
| Task 1 — Random versus forward-in-time split | `5db886bce5a44713b250369676f5db0e` | `49d9b076f21d797cd78539fd1a8b9a851c95a766` |
| Task 3 — Baseline, paired bootstrap and ranking sensitivity | `b535a0952aa64c4897a8525bb5ff14e5` | `49d9b076f21d797cd78539fd1a8b9a851c95a766` |

Both investigations finished and recorded clean Git state and the original production holdout reference. Task 1 used a sampled evaluation cohort; Task 3 used the full frozen holdout. The event fingerprints have different column scopes, as documented in the thin notebook.

- [Task 1 investigation](http://localhost:5000/#/experiments/2/runs/5db886bce5a44713b250369676f5db0e)
- [Task 3 investigation](http://localhost:5000/#/experiments/2/runs/b535a0952aa64c4897a8525bb5ff14e5)

## 7. Verification scope and outstanding evidence

- Automated training, gate and API tests were reported passing (89 tests at the API integration stage); the serving Docker build, live recommendation and version 1 database logging were subsequently verified on the VM.
- CI uses `MLFLOW_TRACKING_URI=none` explicitly because it is independent of the private tracking server. These automated gate executions are not recorded as remote MLflow runs. Deliberate production training and notebook investigations are tracked.
- The custom registry CLI checks eligibility; it is not a server-wide access control policy. The failed Run 3 was absent from the registry. A captured CLI rejection for a registration attempt on Run 3 has not been supplied.
- Transcribe the full Run 3 Git commit and, if needed, its effective fitting counts and fingerprints from MLflow. Preserve the terminal screenshots showing the alias movements and `/ready` outputs as supporting evidence. The latest GitHub Actions result should be verified separately.
- Model card attachment and peer review belong to RD2 Task 6 and are not claimed as completed here.
