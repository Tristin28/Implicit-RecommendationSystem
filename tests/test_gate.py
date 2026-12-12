import json
from pathlib import Path

import pytest

from recs import gate
from recs.window import HoldoutChangedError


@pytest.fixture
def cfg(monkeypatch):
    config = {
        "GATE_METRIC": "recall@20",
        "GATE_THRESHOLD": 0.25,
        "N_SLOTS": 20,
    }

    monkeypatch.setattr(
        gate, "load_config", lambda: config
    )

    monkeypatch.setattr(
        gate, "load_dotenv", lambda: None
    )

    monkeypatch.setattr(
        gate, "setup_logging", lambda **kwargs: None
    )

    return config

@pytest.mark.parametrize(
    "value, threshold, expected",
    [
        (0.26, 0.25, True),
        (0.25, 0.25, True),
        (0.24, 0.25, False),
        (0.0, 0.0, True),
        (1.0, 1.0, True),
    ],
)
def test_gate_passes(value, threshold, expected):
    assert gate.gate_passes(value, threshold) == expected


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_metric(value):
    with pytest.raises(ValueError, match="Invalid metric"):
        gate.gate_passes(value, 0.25)


@pytest.mark.parametrize(
    "threshold",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="Invalid gate threshold"):
        gate.gate_passes(0.26, threshold)

@pytest.fixture
def mock_training(monkeypatch):

    def configure(score):

        def fake_training(cfg, *, output_dir):
            artefact_path = Path(output_dir) / "model.joblib"

            metrics = {
                "test": {
                    "item-kNN + category context": {
                        "recall@20": score,
                        "NDCG@20": 0.15,
                    }
                }
            }

            metadata = {
                "selected_model": "item-kNN + category context"
            }

            artefact_path.with_suffix(
                ".metrics.json"
            ).write_text(
                json.dumps(metrics),
                encoding="utf-8",
            )

            artefact_path.with_suffix(
                ".metadata.json"
            ).write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )

            return artefact_path

        monkeypatch.setattr(
            gate, "_run_training", fake_training
        )

    return configure

def test_gate_success(cfg, mock_training):
    mock_training(0.26)

    assert gate.main() == 0


def test_gate_at_threshold(cfg, mock_training):
    mock_training(0.25)

    assert gate.main() == 0

def test_gate_below_threshold(cfg, mock_training):
    mock_training(0.24)

    assert gate.main() == 1

def test_gate_holdout_changed(cfg, monkeypatch):
    def fake_training(cfg, *, output_dir):
        raise HoldoutChangedError(
            "Holdout fingerprint changed."
        )

    monkeypatch.setattr(
        gate, "_run_training", fake_training
    )

    assert gate.main() == 2

def test_gate_unexpected_error(cfg, monkeypatch):

    def fake_training(cfg, *, output_dir):
        raise RuntimeError("Training failed.")

    monkeypatch.setattr(
        gate, "_run_training", fake_training
    )

    assert gate.main() == 3

def test_gate_invalid_threshold(cfg):
    cfg["GATE_THRESHOLD"] = 1.5

    assert gate.main() == 3


def test_gate_invalid_metric(cfg):
    cfg["GATE_METRIC"] = "accuracy"

    assert gate.main() == 3


def test_gate_invalid_slots(cfg):
    cfg["N_SLOTS"] = 10

    assert gate.main() == 3