"""Visitor-level ranking metrics and paired holdout comparisons."""

import numpy as np
import pandas as pd

def evaluate(w, rec, *, cfg) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    n = cfg["N_SLOTS"]
    t = w.tg.merge(rec, on=["visitor", "itemid"], how="left")
    t["hit"] = t["rank"].notna()
    t["gain"] = np.where(t.hit, 1 / np.log2(t["rank"].fillna(0) + 2), 0.0)
    per = t.groupby("visitor").agg(n=("hit", "size"), hits=("hit", "sum"), dcg=("gain", "sum"))
    per["recall"] = per.hits / per.n
    per["ndcg"] = per.dcg / np.cumsum(1 / np.log2(np.arange(n) + 2))[np.minimum(per.n.values, n) - 1]
    per = per.join(w.vis.set_index("visitor")[["returning", "seed_cold"]])
    out = {"recall@20": per.recall.mean(), "NDCG@20": per.ndcg.mean(),
           "recall@20 · new visitors": per.loc[~per.returning, "recall"].mean(),
           "recall@20 · returning": per.loc[per.returning, "recall"].mean(),
           "recall@20 · cold seed": per.loc[per.seed_cold, "recall"].mean(),
           "hit rate · carted items": t.loc[t.cart, "hit"].mean(), "hit rate · cold items": t.loc[t.cold, "hit"].mean(),
           "items shown": rec.itemid.nunique()}
    return out, per, t


def paired_bootstrap_comparison(baseline, hybrid, *, seed, repetitions=10_000):
    """Compare visitor-indexed scores from evaluate() with paired percentile intervals."""
    if (
        baseline.empty
        or not baseline.index.is_unique
        or not hybrid.index.is_unique
        or len(baseline) != len(hybrid)
        or not baseline.index.isin(hybrid.index).all()
    ):
        raise ValueError("Both models must have scores for the same non-empty set of visitors.")
    if repetitions < 1:
        raise ValueError("At least one bootstrap repetition is required.")

    metrics = ["recall", "ndcg"]
    baseline_scores = baseline[metrics].to_numpy(dtype=float)
    hybrid_scores = hybrid.loc[baseline.index, metrics].to_numpy(dtype=float)
    scores = np.stack((baseline_scores, hybrid_scores, hybrid_scores - baseline_scores), axis=-1)
    if not np.isfinite(scores).all():
        raise ValueError("Visitor scores must be finite.")

    rng = np.random.default_rng(seed)
    sample_means = np.empty((repetitions, *scores.shape[1:]))
    for i in range(repetitions):
        visitors = rng.integers(len(scores), size=len(scores))
        sample_means[i] = scores[visitors].mean(axis=0)

    baseline_observed = np.array([baseline[metric].mean() for metric in metrics])
    hybrid_observed = np.array([hybrid[metric].mean() for metric in metrics])
    observed = np.column_stack((baseline_observed, hybrid_observed, hybrid_observed - baseline_observed))
    lower, upper = np.percentile(sample_means, [2.5, 97.5], axis=0)
    columns = pd.MultiIndex.from_product([
        ["Popularity", "Production hybrid", "Improvement (hybrid − baseline)"],
        ["Observed", "95% CI lower", "95% CI upper"],
    ])
    return pd.DataFrame(
        np.stack((observed, lower, upper), axis=-1).reshape(len(metrics), -1),
        index=pd.Index(["Recall@20", "NDCG@20"], name="Metric"),
        columns=columns,
    )
