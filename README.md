## MLflow: training, model registration and deployment

The Retailrocket recommendation system uses MLflow 3.17.2 for experiment tracking, model registration and champion-based serving. Production training runs are recorded in `retailrocket-recs`; diagnostic notebook investigations are recorded separately in `retailrocket-investigations`.

Training and registry commands run on the development machine. PostgreSQL, the MLflow server and the inference API run in Docker on the VM. MLflow stores metadata in PostgreSQL and model artefacts in the persistent `mlflow-artifacts` Docker volume. The API retrieves the registered champion at startup, rather than loading a manually mounted Joblib file.

### 1. Prepare the development environment

Run commands from the repository root. Use Python 3.13 (the project has been tested with Python 3.13.5).

```bash
# Development machine: create the training environment if needed.
python3.13 -m venv .venv-training
source .venv-training/bin/activate
make install
python -m pip check
```

The `make install` target installs the training/testing and serving requirements into the development environment so CI can test both components. The production API image installs only `requirements-serving.txt`.

Create `.env` from `env.example` if it does not already exist. Preserve existing settings, including the pseudonymisation key and dataset configuration. Set the tracking URI on the development machine:

```dotenv
MLFLOW_TRACKING_URI=http://localhost:5000
```

Do not commit `.env`, passwords or pseudonymisation keys. Use the same pseudonymisation key when reproducing earlier training results and the frozen holdout.

### 2. Start the tracking infrastructure

On the VM, enter the existing project directory containing `compose.yaml`. Ensure its `.env` contains the required database credentials.

```bash
docker compose up -d --wait db
docker compose exec db psql -U recs -d recs -c "\l"
```

On a fresh PostgreSQL volume, `db/init.sql` creates the `mlflow` database during initialisation. If an existing volume predates this configuration and `mlflow` is absent from the database list, create it once:

```bash
docker compose exec db createdb -U recs mlflow
```

Start the tracking server:

```bash
docker compose up -d --build mlflow
docker compose ps
docker compose logs --tail=50 mlflow
```

The VM publishes MLflow on its loopback interface at port 5000. On the development machine, open a separate terminal and establish an SSH tunnel, replacing `user@vm-host` with the VM's SSH login:

```bash
ssh -N -L 5000:localhost:5000 user@vm-host
```

Keep the tunnel open while using the client. Open <http://localhost:5000> to inspect experiments and the model registry. The API container uses `http://mlflow:5000` over the internal Docker network; it does not use this SSH tunnel.

### 3. Run checks and train a model

On the development machine, activate `.venv-training` and verify the source state before executing an official training run:

```bash
source .venv-training/bin/activate
git status
git rev-parse HEAD
MLFLOW_TRACKING_URI=none make ci
```

CI runs lint, unit tests, data validation, the knowledge quality gate and the model quality gate in that order. The knowledge gate verifies the pinned Retailrocket catalogue against the release manifest on every CI run. The separate model gate requires Recall@20 of at least 0.25 on the frozen holdout. See [ADR-0002](docs/adr/0002-knowledge-layer-representation.md) for the knowledge release commands.

The Stage 5 knowledge gate verifies `kg-v1.1`, which uses a simulated taxonomy reassignment stored as one version-controlled CSV row. To reconstruct either version in the same checkout, select its manifest:

```bash
python -m recs.knowledge_release verify knowledge/releases/kg-v1.0.json --inspect-category 342
python -m recs.knowledge_release verify knowledge/releases/kg-v1.1.json --inspect-category 342
```

Verification requires the exact Retailrocket v2 source files and any change file named by the selected manifest. Item-level RDF is constructed on demand. The production model gate continues to use the original taxonomy.

Automated CI checks disable tracking because the GitHub-hosted runner cannot directly reach the private tracking server. Normal training requires tracking. An unreachable tracking server raises an error.

Run full-history production training from a clean Git working tree:

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 recs-train
```

To reproduce the predefined shorter-window investigation (60-day final fitting window):

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 \
  recs-train --train-start 2015-07-06
```

The override affects this invocation only. The validation and holdout boundaries, evaluation histories and quality gate remain fixed. Do not select or repeatedly adjust fitting windows against the frozen holdout merely to pass the gate.

Inspect the resulting run in `retailrocket-recs`. Verify that the run is `FINISHED`, its metrics, parameters and fingerprints are recorded, `git_commit` matches the source commit, `git_dirty` is `false`, and its logged model is available. The gate requires Recall@20 >= 0.25 on the frozen holdout. A run can finish successfully while failing this gate; failed candidates remain recorded but must not be registered.

### 4. Register eligible models

The registry CLI applies the project's eligibility checks before creating a registered version. Use the run ID printed by `recs-train` or shown in the MLflow UI.

```bash
recs-registry register --run-id RUN_ID
recs-registry show
```

Replace `RUN_ID` with the actual production training run ID. The following commands identify the two eligible runs from RD2 (already registered as versions 1 and 2 in the demonstrated registry):

```bash
recs-registry register --run-id 88f164a4904a477e8d9ace70db64992d
recs-registry register --run-id cd89cdc85feb45dbbecfdfb9b1cab65a
```

The shorter-window run `447e515ac41f466785c542beadf48472` failed the gate and must remain unregistered. Inspect the registry before registering or promoting a model. Version numbers are assigned by MLflow and may differ on a newly initialised registry.

The authorised model owner selects the champion explicitly; a gate pass does not automatically deploy a model. The registry CLI enforces project policy, but direct access to MLflow is not subject to those custom CLI checks. See [the registration ADR](docs/decisions/rd2-model-registration.md).

### 5. Deploy the champion

On the development machine, select the eligible registered version (version 1 in the demonstrated registry):

```bash
recs-registry alias champion 1
recs-registry show
```

Synchronise the committed application source to the existing VM project directory before building a new API image. Preserve the VM's `.env`, local data and Docker volumes. On the VM:

```bash
docker compose up -d --build api
docker compose ps
docker compose logs --tail=50 api
```

The API is configured through `MLFLOW_TRACKING_URI=http://mlflow:5000` and `MODEL_URI=models:/retailrocket-recs@champion` in `compose.yaml`. It resolves the alias to a concrete version and loads that model into memory at startup. No local model mount is required.

Check liveness and readiness from the VM:

```bash
curl -i http://localhost:8888/health
curl -i http://localhost:8888/ready
```

`/health` returns HTTP 200 when the process is alive. `/ready` and `/recommend` return HTTP 503 until a model is loaded. Failed model-loading attempts are retried every five seconds. When the champion is loaded, readiness should return HTTP 200 with a response such as:

```json
{"ready": true, "model_version": "retailrocket-recs/1"}
```

Verify live inference:

```bash
curl -X POST http://localhost:8888/recommend \
  -H 'Content-Type: application/json' \
  -d '{"seed":86962,"history":[270194,336863]}'
```

The response contains the recommendation list and the concrete `model_version`. Verify that the same version was stored in PostgreSQL:

```bash
docker compose exec db psql -U recs -d recs \
  -c "SELECT id, seed, model_version, created_at FROM predictions ORDER BY id DESC LIMIT 3;"
```

### 6. Promote another version and roll back

The following example reproduces the demonstrated promotion from version 1 to version 2 and rollback to version 1. Check that the corresponding versions are eligible and ready before changing the alias.

**Promote — development machine:**

```bash
recs-registry alias champion 2
recs-registry show
```

**Apply the change — VM:**

```bash
# The running API still serves version 1 before restart.
curl http://localhost:8888/ready
docker compose restart api
# Check readiness again once model loading succeeds.
curl http://localhost:8888/ready
```

The expected loaded version after restart is `retailrocket-recs/2`. Submit a recommendation request and check PostgreSQL if verifying end-to-end prediction lineage for the promoted version.

**Roll back — development machine:**

```bash
recs-registry alias champion 1
recs-registry show
```

**Apply the rollback — VM:**

```bash
docker compose restart api
curl http://localhost:8888/ready
```

Once ready, the API should again report `retailrocket-recs/1`. Moving the alias does not change an already running API's loaded model. No training, image rebuild or model-file transfer is required for promotion or rollback. A single-instance restart can briefly interrupt service.

Record the reason for the alias change, previous and new versions, associated run IDs and verification result. The model owner is responsible for these operations; CI does not change the champion.

### 7. Attach the model card

After completing the monitoring policy and peer review (RD2 Task 6), attach the updated Markdown model card to the intended registered version, for example version 1:

```bash
recs-registry card 1 docs/model_card.md
```

This updates the version's description in MLflow without modifying the trained model. Verify the description in the MLflow registry UI.

### 8. Troubleshooting and persistent storage

| Symptom | Check or action |
|---|---|
| MLflow client cannot connect | Verify the server is running on the VM, the SSH tunnel remains open, and the development tracking URI is correct. |
| MLflow reports that its database does not exist | Check the database list; initialise the missing database once as described above. |
| API is alive but not ready | Check `docker compose logs api`, the MLflow service, champion alias and serving dependencies. |
| Alias changes but API still serves the old version | Restart only the API and check `/ready` after loading. |
| Registration rejected | Inspect the run's status, gate result, Git lineage, holdout fingerprint and logged model. Do not bypass the eligibility checks. |

Use `docker compose stop` to stop services without removing their containers. Preserve both the `db-data` and `mlflow-artifacts` volumes. Do not use `docker compose down -v` unless intentionally deleting persistent data: it can remove the prediction database, tracking/registry metadata and trained model artefacts.

For the design rationale and experimental evidence, see [the registration ADR](docs/decisions/rd2-model-registration.md), [the quality gate ADR](docs/adr/0001-quality-gate.md) and [the predefined fitting-window decision](docs/decisions/rd2-task4-stage5-training-window.md).
