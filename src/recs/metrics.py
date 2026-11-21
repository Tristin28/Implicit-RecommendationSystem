"""Prometheus metrics; names match the Session 4 dashboard."""
from prometheus_client import Counter, Histogram

PREDICTIONS = Counter(
    "predictions",
    "Number of recommendation requests successfully answered",
)
LATENCY = Histogram(
    "prediction_latency_seconds",
    "Seconds spent calculating and storing a recommendation",
)
INPUTS = Histogram(
    "prediction_input",
    "Number of historical product IDs in a request",
    buckets=[0, 1, 2, 3, 5, 10, 20, 40, 80, 160, 320],
)
