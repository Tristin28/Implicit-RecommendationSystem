# Replay frozen and weekly refitted recommenders on shared cohorts

RD2 Task 5 uses the Monday-to-Sunday periods from the input drift investigation. The original Task 14 notebook, Section 6 cell 27, compares a 6 July 2015 item-kNN fit with expanding-history Monday fits. This stage repeats that comparison and applies both fitting policies to the deployed category-context algorithm.

Use one seeded evaluation window per week. Both policies receive the week's first event for each scored visitor, all pre-week history, the full exclusion set and the same eligible targets. The fitted state is independent of request history. Fit on interactions strictly before the fitting Monday. Read the latest item-category snapshot at or before that cutoff. The dataset provides one category tree shared across the replay. The frozen policy retains the July 6 neighbour matrix and vocabulary, popularity fallback, category mapping and rankings, and serving lookup tables. The weekly policy rebuilds the same components. The two recommenders share neighbours and global popularity within each fit, and the two policies share the first fit. Sampled batch-to-request parity checks use each policy's own fitted serving tables.

Use the original 14-day popularity look-back and 0.25 history weight, selected on 21 August through 3 September 2015. The earlier weeks therefore use a retrospective fixed configuration. Keep the final partial week for comparison with cell 27 and also report means over complete weeks. Apply the configured exclusive dataset end. The hour of padding in cell 27 has no effect on the available log because its last event precedes the configured end. Compute target coverage as the share of eligible visitor–target pairs whose items are in the fitted neighbour vocabulary. Weeks without eligible targets have undefined coverage and ranking metrics.

The fingerprinted fortnight remains the production quality gate. The replay uses offline log outcomes, and the dataset provides snapshot timestamps without catalogue arrival times. Replaying a weekly policy estimates its offline ranking performance under those assumptions.

## Combined investigation and evidence

The combined table uses the consecutive replay calendar beginning at the configured freeze Monday. Each observed week must agree on event count and boundary flag. A zero-event replay week can have unavailable monitoring measurements and is identified by `monitoring_available`. The complete input monitoring table includes the pre-freeze weeks. The figure uses the replay calendar for both PSI series, hybrid Recall@20 and shared item-kNN vocabulary coverage. Category and popularity candidates extend the hybrid candidate space beyond this coverage measure.

MLflow step zero is the earliest Monday represented in either investigation table. Steps increase by one every calendar week. `metric-step-calendar.csv` lists the inclusive Monday and exclusive following Monday for each step, with source availability. The weekly performance CSV also gives the effective evaluation end when the dataset ends midweek. Weekly fit metrics describe actual fits, including one shared initial fit. Missing and non-finite metric values are omitted from MLflow histories and represented by blank CSV values. Summary metrics use separate keys. The JSON metadata records PSI peak weeks and the matching maxima.

Event fingerprints use the cleaned `ts`, `visitor`, `ev` and `itemid` columns in existing row order, before the exclusive dataset end or each fitting cutoff. Property fingerprints cover all supplied cleaned snapshots. As-of operations still apply their event or fit cutoffs, and re-filing counts use the entire calendar week as in Stage 2. Weekly cohort fingerprints record the scored seeds and targets, visitor and target flags, and pre-week request history. The production holdout is verified separately against the configured SHA-256 before replay begins. Evidence includes only aggregate tables, fingerprint metadata and figures.

## Execute the final run

After committing, run the following from the repository root with the usual dataset and pseudonymisation key available. Use the tracking URI for the intended MLflow server. The example uses the project's local server.

```sh
git status --short
unset MLFLOW_RUN_ID
MLFLOW_TRACKING_URI=http://localhost:5000 .venv-notebook/bin/jupyter lab notebooks/thin_notebook.ipynb
```

Check that `git status --short` is empty. In a fresh `recs-notebook` kernel, go directly to **RD2 Task 5 · Weekly drift and model performance replay**. Run the first code cell in that section once, then run its supplementary display cells. The first cell prints the run ID for `Task 5 - Weekly drift and model performance replay` in `retailrocket-investigations`. The same evidence files are written under `data/task5-investigation/`. The earlier Task 1 and Task 3 sections can be skipped. For preliminary local execution, launch Jupyter with `MLFLOW_TRACKING_URI=none`.
