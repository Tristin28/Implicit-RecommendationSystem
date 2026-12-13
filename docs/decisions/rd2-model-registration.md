# ADR: Model registration, promotion and rollback

**Status:** Accepted and implemented; promotion and rollback demonstrated  
**Date:** 13 December 2026  
**Scope:** ARI3217 — Reflective Diary 2, Task 4  
**System:** Retailrocket implicit-feedback recommendation system

## 1. Context

The recommendation system originally deployed a particular Joblib model by specifying its path through `MODEL_PATH`. Changing the deployed model required selecting another local model file and updating the serving configuration. The file alone did not provide a central mechanism for managing training lineage, deployment candidates and model versions.

MLflow now records production training runs, their parameters, metrics, Git commit, data fingerprints, quality gate decision and packaged inference model. PostgreSQL stores tracking and registry metadata, while the persistent Docker volume `mlflow-artifacts` stores the model artefacts. The MLflow server exposes these resources through its client API.

Recording a training run is deliberately separate from registering a model and selecting it for production. A failed candidate is still useful evidence and must remain traceable.

## 2. Decision

Use the MLflow Model Registry under the model name `retailrocket-recs`. Register only eligible production training runs through the project's `recs-registry` CLI. The authorised model owner explicitly assigns the `champion` alias to the registered version selected for deployment.

The production API resolves `models:/retailrocket-recs@champion` to a concrete registered version at startup, loads that version through MLflow PyFunc and retains it in memory. Model selection is therefore decoupled from the application image and the local `models/` directory.

The original inference implementation remains unchanged: the packaged PyFunc model wraps the existing `serve()` function and contains the corresponding Joblib inference bundle.

## 3. Registration eligibility

The registration workflow checks that:

| Requirement | Acceptance condition |
|---|---|
| Training execution | The MLflow run has status `FINISHED`. |
| Run purpose | The run belongs to the production experiment `retailrocket-recs`, not the diagnostic experiment `retailrocket-investigations`. |
| Quality gate | `gate_passed` is `true`. |
| Gate policy | The recorded metric and threshold match the current configured gate: Recall@20 >= 0.25. |
| Git lineage | A valid full Git commit SHA is recorded and `git_dirty` is `false`. |
| Evaluation integrity | The recorded holdout SHA-256 matches the configured frozen holdout. |
| Model availability | The logged model URI exists, refers to the same training run and the logged model is ready. |

The registered version references the previously logged model and its training run. Registration does not retrain the model. The registry workflow also rechecks eligibility and readiness before assigning an alias.

The frozen holdout begins on 4 September 2015 and ends at the exclusive cutoff of 18 September 2015, 03:00:00. Its configured seed-and-target fingerprint is:

```text
b8bd4e5b5fb7d7d5cbf1a6aa5cc5dd1f911f7d330bde17f009fa04be1ce57559
```

Recall@20 is the existing primary gate metric; NDCG@20 remains a complementary ranking-quality metric. The threshold is retained from the quality-gate ADR (`docs/adr/0001-quality-gate.md`). A failed run is not grounds for lowering the threshold or repeatedly adjusting the fitting window against the frozen holdout.

## 4. Evidence supporting the decision

Three production training runs were executed. Runs 1 and 2 used the full fitting history; Run 2 was an independent execution intended to verify reproducibility of the observed results. Run 3 used the predefined 60-day final fitting window, starting on 6 July 2015 and ending at the same exclusive fitting cutoff of 4 September 2015.

The shorter window was selected before its holdout score was observed. Its rationale was to investigate whether recent interactions better represent current behaviour, at the potential cost of removing historical item co-occurrence information. The evaluation cohort, histories, holdout and quality gate were preserved.

| Run | Final fitting window | Recall@20 | NDCG@20 | Gate | Registration |
|---|---|---:|---:|---|---|
| 1 — Original full history | 3 May–4 Sep 2015 | 0.255888 | 0.147593 | Passed | Version 1 |
| 2 — Reproducibility check | 3 May–4 Sep 2015 | 0.255888 | 0.147593 | Passed | Version 2 |
| 3 — Shorter fitting window | 6 Jul–4 Sep 2015 | 0.244708 | 0.135368 | Failed | Not registered |

Relative to the full-history candidate, the shorter window reduced Recall@20 by approximately 1.118 percentage points (4.37% relative) and NDCG@20 by 0.012225 (8.28% relative). Recall@20 was approximately 0.529 percentage points below the gate threshold. Both configurations selected a 14-day popularity look-back and a history weight of 0.25.

These observations favour retaining the full fitting history under the tested conditions. They are consistent with the loss of useful historical information, but do not establish which individual component caused the deterioration or that shorter windows are always inferior.

Run 3 completed successfully as an execution (`FINISHED`) but failed the model quality gate (`gate_passed: false`). Its run metadata and model artefacts remain stored in MLflow, while it is excluded from the registry. This preserves evidence of the rejected alternative without making it an eligible deployment candidate.

### Traceability

| Run | MLflow run ID | Git commit |
|---|---|---|
| 1 | `88f164a4904a477e8d9ace70db64992d` | `9741f721f8cffb64e41159728db4fc1285add786` |
| 2 | `cd89cdc85feb45dbbecfdfb9b1cab65a` | `8946577ebb2adeecb9c12e02db674e7edc9cdd50` |
| 3 | `447e515ac41f466785c542beadf48472` | Recorded in the MLflow run's `git_commit` tag; full value not transcribed here. |

The full-history runs reproduced the same observed metrics, selected hyperparameters and batch-to-request parity checks (1,000/1,000). Their event and holdout fingerprints matched. The commits differ because subsequent project changes were committed between the runs. Equal metrics do not establish that the models are byte-for-byte identical or that all possible predictions are identical.

## 5. Champion selection and promotion policy

Version 1 was selected as the initial champion because it was the first verified full-history candidate. Version 2 reproduced its observed evaluation performance, so there was no measured performance advantage justifying a preference for version 2. Both passed the same gate.

Passing the quality gate is necessary for registration, but does not automatically authorise deployment. Promotion is a deliberate action by the model owner. The `champion` alias identifies the selected version rather than being a permanent property of a model version. Moving it does not modify the trained model or its original training-run record.

The project owner, acting as the ML engineer, is responsible for registration, promotion and rollback. In a team setting, these operations should be restricted to the designated model owner or an authorised delegate. Before moving the alias, the operator should verify the candidate's gate result, lineage, model readiness and suitability for the intended deployment, and record the reason, previous and new versions, associated run IDs and outcome. Automated CI does not move the alias.

This policy is enforced by the project's CLI and operational procedure, not by server-wide authorisation controls. A user with direct access to MLflow may bypass the custom registration checks. Role-based access restrictions would be needed to enforce the policy across all access paths in a wider deployment.

## 6. Operational procedure and demonstrated rollback

The registry commands are executed from the Mac's training environment, using the MLflow client through the SSH tunnel to the VM-hosted server. The API container connects to the server through Docker's internal network at `http://mlflow:5000`.

Register eligible runs and inspect the registry:

```bash
recs-registry register --run-id 88f164a4904a477e8d9ace70db64992d
recs-registry register --run-id cd89cdc85feb45dbbecfdfb9b1cab65a
recs-registry show
```

Promotion and rollback consist of moving the alias on the Mac and restarting only the API service on the VM. For example, promote version 2:

```bash
# Mac
recs-registry alias champion 2

# VM, from the project directory
docker compose restart api
curl http://localhost:8888/ready
```

Roll back to version 1:

```bash
# Mac
recs-registry alias champion 1

# VM, from the project directory
docker compose restart api
curl http://localhost:8888/ready
```

On 13 December 2026, the following sequence was demonstrated:

| Operation | Champion alias | Version loaded by API |
|---|---|---|
| Initial deployment | 1 | `retailrocket-recs/1` |
| Alias moved to version 2, before restart | 2 | `retailrocket-recs/1` |
| API restarted | 2 | `retailrocket-recs/2` |
| Alias moved back to version 1 and API restarted | 1 | `retailrocket-recs/1` |

All three deployed readiness checks returned `ready: true`. No retraining, rebuilding of the image or manual model-file transfer was needed for the alias changes. The final champion was restored to version 1.

This demonstrates technical rollback between two independently trained eligible versions. It does not demonstrate recovery from an observed degradation in production performance, because both registered versions have the same observed evaluation scores. The failed shorter-window candidate was deliberately not deployed.

The API loads the model once per process startup. Moving the alias alone does not affect an already loaded model. During startup, `/health` indicates process liveness, while `/ready` and `/recommend` return HTTP 503 until the model is loaded. Failed loading attempts are retried every five seconds. Restarting a single API instance may briefly interrupt service; this is not a zero-downtime deployment mechanism.

## 7. Prediction lineage

The API reports the concrete registered version in `/ready` and recommendation responses, and stores it in the existing PostgreSQL `predictions.model_version` column. It does not store the movable `champion` alias as the version identifier.

A live recommendation request returned 20 items using `retailrocket-recs/1`. PostgreSQL prediction records 10806 and 10807 both recorded that version for seed item 86962. Earlier record 10805 retained its original local Joblib model identifier, preserving historical lineage.

The resulting traceability chain is:

```text
Prediction -> registered model version -> MLflow training run
           -> Git commit, parameters, metrics and data fingerprints
```

The live rollback evidence establishes version 2 loading through `/ready`; a version 2 prediction insert was not captured in the supplied evidence.

## 8. Alternatives and consequences

| Alternative | Reason not selected |
|---|---|
| Continue deploying a hard-coded local Joblib path | Requires manual model selection and distribution, and lacks central alias-based model management. |
| Register models manually in the MLflow dashboard | Relies on operators remembering the project's eligibility checks; MLflow does not inherently interpret the custom gate tag as a registration restriction. |
| Automatically promote every passing model | A gate pass establishes eligibility, not that replacement of the current champion is warranted. Human approval is retained. |
| Automatically reload whenever the alias changes | Adds runtime registry dependency and model replacement complexity. Startup-only loading was selected for the present single-instance deployment. |

The selected approach provides centralised model versioning, explicit deployment control and reproducible lineage, with simple rollback. It adds a dependency on MLflow during API startup and requires the operator to restart the API when changing the champion. Persistent metadata and artefact storage must both be retained to recover registered models.

## 9. CI and documentation boundary

Normal deliberate training runs and notebook investigations are tracked in MLflow. The automated CI gate explicitly uses `MLFLOW_TRACKING_URI=none` because the GitHub-hosted runner cannot directly reach the private VM-hosted tracking server. This is a documented exception: CI continues to execute lint, tests, data validation and the quality gate without creating remote tracking runs or registering models. An enabled tracking server that is unavailable is not silently treated as disabled.

The model card will be finalised under RD2 Task 6, after the monitoring policy and peer review, and attached to the appropriate registered version using `recs-registry card <version> docs/model_card.md`.

## Related sources and decisions

- ARI3217 Reflective Diary, Entry 2, Task 4 (tracking, registration, champion and rollback) and report policy requirement.
- ARI3217 Session 6: MLOps and Tracking, Sections 3.4 and 4 (registration, aliases and registry-based serving).
- `docs/adr/0001-quality-gate.md` — quality gate metric and threshold decision.
- `docs/decisions/rd2-task4-stage5-training-window.md` — motivation and predefined shorter fitting window.
- MLflow experiment `retailrocket-recs` — the three production runs listed above.
