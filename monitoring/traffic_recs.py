"""Generate realistic recommendation requests; measure observed HTTP p95 latency."""
import argparse
import json
import math
import random
import statistics
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import joblib


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local path of .joblib used by API")
    parser.add_argument("--url", default="http://localhost:8888/recommend")
    parser.add_argument("--rate", type=float, default=5.0, help="Requests per second")
    parser.add_argument("--duration", type=float, default=60.0, help="Seconds")
    parser.add_argument("--mean-history", type=float, default=2.0)
    parser.add_argument("--sd-history", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42, help="Random generator seed")
    args = parser.parse_args()
    if args.rate <= 0 or args.duration <= 0 or args.sd_history < 0:
        parser.error("rate and duration must be positive; sd-history cannot be negative")

    bundle = joblib.load(args.model)
    items = [int(item) for item in bundle["serve_kwargs"]["knn"].items]
    if len(items) < 2:
        raise ValueError("Expected at least 2 known product IDs")

    rng = random.Random(args.seed)
    response_times_ms = []
    failures = 0
    sent = 0
    end_at = time.monotonic() + args.duration

    while time.monotonic() < end_at:
        start = time.monotonic()
        seed = rng.choice(items)
        history_len = min(max(0, round(rng.gauss(args.mean_history, args.sd_history))), 40)
        history = [item for item in rng.sample(items, min(history_len + 1, len(items))) if item != seed][:history_len]
        payload = json.dumps({"seed": seed, "history": history}).encode()
        request = Request(
            args.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sent += 1
        try:
            with urlopen(request, timeout=15) as response:
                json.load(response)
            response_times_ms.append((time.monotonic() - start) * 1000)
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            failures += 1
            if failures <= 5:
                print(f"Request {sent} failed: {exc}")
        elapsed = time.monotonic() - start
        time.sleep(max(0.0, 1.0 / args.rate - elapsed))

    print(f"Requests attempted: {sent}; successful: {len(response_times_ms)}; failed: {failures}")
    if response_times_ms:
        sorted_ms = sorted(response_times_ms)
        p95 = sorted_ms[math.ceil(len(sorted_ms) * 0.95) - 1]
        print(f"Mean HTTP latency: {statistics.mean(sorted_ms):.2f} ms; p95 HTTP latency: {p95:.2f} ms")


if __name__ == "__main__":
    main()
