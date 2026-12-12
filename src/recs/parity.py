from recs.serve import serve

def check_batch_request_parity(
    window,
    batch,
    serve_kwargs,
    *,
    seed,
    sample_size=1000,
):
    if sample_size <= 0 or window.vis.empty:
        raise ValueError(
            "Parity requires a non-empty visitor sample."
        )

    sample = window.vis.sample(
        n=min(sample_size, len(window.vis)),
        random_state=seed,
    )

    hist_of = (
        window.hist.groupby("visitor")
        .itemid.apply(list)
    )

    batch_lists = (
        batch.sort_values(["visitor", "rank"])
        .groupby("visitor")
        .itemid.apply(list)
    )

    mismatches = 0

    for visitor, item in zip(sample.visitor, sample.seed):
        expected = batch_lists.get(visitor, [])

        actual = serve(
            item,
            hist_of.get(visitor, []),
            **serve_kwargs,
        )

        if actual != expected:
            mismatches += 1

    if mismatches:
        raise ValueError(
            f"Batch-request parity failed: "
            f"{mismatches}/{len(sample)} mismatches."
        )

    return len(sample)