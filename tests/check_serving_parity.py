
import json
import os
from urllib.request import Request, urlopen

import joblib
from recs.serve import serve

# Use the local bundle corresponding to the registered version under test.
bundle = joblib.load(os.environ["MODEL_FILE"])
model_version = os.environ["EXPECTED_MODEL_VERSION"]
kwargs = bundle["serve_kwargs"]
items = kwargs["knn"].items

# Check the stored item-to-matrix mapping
assert list(kwargs["pos"].index) == list(items)
assert kwargs["knn"].S.shape == (len(items), len(items))

# Check that the API is using the same model version
with urlopen("http://localhost:8888/ready") as response:
    assert json.load(response) == {"ready": True, "model_version": model_version}

# Test known products, history and an unknown product
test_cases = [
    (int(items[0]), []),
    (int(items[0]), [int(items[1]), int(items[2])]),
    (-1, []),
]

for seed, history in test_cases:
    expected = [
        int(item)
        for item in serve(seed, history, **kwargs)
    ]

    body = json.dumps({
        "seed": seed,
        "history": history,
    }).encode()

    request = Request(
        "http://localhost:8888/recommend",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request) as response:
        result = json.load(response)

    assert result == {"recommendations": expected, "model_version": model_version}

print(f"PASS: {len(test_cases)} / {len(test_cases)} exact matches")
