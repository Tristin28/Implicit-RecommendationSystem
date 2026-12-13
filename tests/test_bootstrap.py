import numpy as np
import pandas as pd

from recs.evaluation import paired_bootstrap_comparison


def test_paired_bootstrap_matches_visitors_and_resamples_them_together():
    baseline = pd.DataFrame(
        {"recall": [0, 0.25, 0.5], "ndcg": [0.125, 0.25, 0]},
        index=[1, 2, 3],
    )
    hybrid = (baseline + [0.25, 0.125]).iloc[::-1]
    seed, repetitions = 3217, 100

    comparison = paired_bootstrap_comparison(baseline, hybrid, seed=seed, repetitions=repetitions)
    repeat = paired_bootstrap_comparison(baseline, hybrid, seed=seed, repetitions=repetitions)

    visitors = np.random.default_rng(seed).integers(len(baseline), size=(repetitions, len(baseline)))
    baseline_means = baseline.to_numpy()[visitors].mean(axis=1)
    bounds = np.percentile(baseline_means, [2.5, 97.5], axis=0).T
    interval_columns = ["95% CI lower", "95% CI upper"]

    pd.testing.assert_frame_equal(comparison, repeat)
    np.testing.assert_allclose(comparison["Popularity"][interval_columns], bounds)
    np.testing.assert_allclose(
        comparison["Production hybrid"][interval_columns],
        bounds + [[0.25], [0.125]],
    )
    np.testing.assert_allclose(
        comparison["Improvement (hybrid − baseline)"],
        [[0.25, 0.25, 0.25], [0.125, 0.125, 0.125]],
    )
