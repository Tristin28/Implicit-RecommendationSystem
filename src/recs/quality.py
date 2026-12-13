import math


def gate_settings(cfg):
    metric = cfg["GATE_METRIC"]
    threshold = float(cfg["GATE_THRESHOLD"])

    if metric != "recall@20" or cfg["N_SLOTS"] != 20:
        raise ValueError("The quality gate requires Recall@20.")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid gate threshold.")
    return metric, threshold


def gate_passes(value, threshold):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid metric value.")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid gate threshold.")
    return value >= threshold
