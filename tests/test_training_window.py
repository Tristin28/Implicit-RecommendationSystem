import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
import yaml

from recs import train
from recs.config import load_config
from recs.data import frame_sha256
from recs.window import holdout_fingerprint, make_window


CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def test_cli_overrides_config_for_one_run(monkeypatch, tmp_path):
    assert load_config(CONFIG)["TRAIN_START"] is None
    raw = yaml.safe_load(CONFIG.read_text())
    del raw["training"]
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw))
    assert load_config(config)["TRAIN_START"] is None

    raw["training"] = {"train_start": "2020-01-02"}
    configured = yaml.safe_dump(raw)
    config.write_text(configured)
    monkeypatch.setenv("CONFIG_PATH", str(config))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "none")
    starts = []

    def capture(cfg):
        starts.append(cfg["TRAIN_START"])
        return tmp_path / "model.joblib"

    monkeypatch.setattr(train, "_run_training", capture)
    train.main(["--train-start", "2020-01-03"])
    train.main([])
    assert starts == [pd.Timestamp("2020-01-03"), pd.Timestamp("2020-01-02")]
    assert config.read_text() == configured


@pytest.mark.parametrize("value", ["", "20200102", "2020-1-2", "2020-02-30", "2020-01-02T00:00:00", "NaT"])
def test_train_start_requires_calendar_date(value):
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        load_config(CONFIG, train_start=value)


@pytest.mark.parametrize("offset", [0, 1])
def test_train_start_must_precede_validation_cutoff(offset):
    cfg = load_config(CONFIG)
    cfg["TRAIN_START"] = cfg["VALID_START"] + pd.Timedelta(days=offset)
    with pytest.raises(ValueError, match="Training start must precede the validation cutoff"):
        train._run_training(cfg)


@pytest.fixture
def synthetic_training(monkeypatch):
    cfg = load_config(CONFIG)
    cfg.update(
        VALID_START=pd.Timestamp("2020-01-04"),
        TEST_START=pd.Timestamp("2020-01-06"),
        DATA_END=pd.Timestamp("2020-01-08"),
        POP_WINDOWS_DAYS=(0,),
    )
    events = pd.DataFrame([
        ("2020-01-01", 1, 90),  # Old visitor history, seen again during both evaluations.
        ("2020-01-01", 2, 91),  # Old item used as a seed at the test cutoff.
        ("2020-01-02", 2, 10),  # Inclusive fitting start.
        ("2020-01-03", 2, 20),
        ("2020-01-04", 1, 10),  # Validation seed, also usable for final fitting.
        ("2020-01-05", 1, 90),
        ("2020-01-05", 1, 20),
        ("2020-01-06", 1, 91),  # Test seed, excluded from final fitting.
        ("2020-01-07", 1, 90),
        ("2020-01-07", 1, 40),
        ("2020-01-08", 1, 50),  # Exclusive evaluation end.
    ], columns=["ts", "visitor", "itemid"]).assign(ts=lambda df: pd.to_datetime(df.ts), ev=0)
    props = pd.DataFrame({
        "ts": pd.to_datetime(["2019-12-31"] * 4 + ["2020-01-07"]),
        "itemid": [90, 91, 10, 20, 91],
        "prop": "categoryid",
        "value": [1, 1, 1, 1, 3],
    })
    tree = pd.DataFrame({"categoryid": [1, 2, 3], "parentid": [2, float("nan"), 2]})
    monkeypatch.setenv("RETAILROCKET_PSEUDONYM_KEY", "synthetic-test")
    monkeypatch.setattr(train, "load_events", lambda cfg: (events.copy(), {}))
    monkeypatch.setattr(train, "load_properties", lambda cfg: (props, {}))
    monkeypatch.setattr(train, "load_category_tree", lambda cfg: tree)
    return cfg, events


def test_empty_validation_fitting_window_is_rejected(synthetic_training, tmp_path):
    cfg, _ = synthetic_training
    cfg["TRAIN_START"] = cfg["VALID_START"] - pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="No fitting events in the validation training window"):
        train._run_training(cfg, output_dir=tmp_path)


def test_fitting_window_preserves_evaluation_and_snapshots(synthetic_training, monkeypatch, tmp_path):
    cfg, events = synthetic_training
    valid_start, test_start, data_end = (cfg[key] for key in ("VALID_START", "TEST_START", "DATA_END"))
    bounds = {"validation": (valid_start, test_start), "test": (test_start, data_end)}
    full_windows = {
        name: make_window(events[events.ts < cutoff], events[(events.ts >= cutoff) & (events.ts < end)], name)
        for name, (cutoff, end) in bounds.items()
    }
    cfg["HOLDOUT_SHA256"] = holdout_fingerprint(full_windows["test"])
    baseline = train._run_training(cfg, output_dir=tmp_path)

    cfg["TRAIN_START"] = pd.Timestamp("2020-01-02")
    fitting = {}
    evaluate = train.evaluate
    hybrid = train.cf_plus_category

    def check_evaluation(window, rec, *, cfg):
        expected = full_windows[window.name]
        for field in ("vis", "tg", "hist"):
            pd.testing.assert_frame_equal(getattr(window, field), getattr(expected, field))
        pd.testing.assert_index_equal(window.excl, expected.excl)
        pd.testing.assert_index_equal(window.warm, expected.warm)
        assert window.n_active == expected.n_active
        assert holdout_fingerprint(window) == holdout_fingerprint(expected)
        return evaluate(window, rec, cfg=cfg)

    def check_hybrid(window, knn, pop, cutoff, snapshot, *, fit_events, **kwargs):
        expected_items = [10, 20] if window.name == "validation" else [10, 20, 90]
        assert set(knn.items) == set(pop) == set(expected_items)
        assert cutoff == snapshot == bounds[window.name][0]
        rec, tops, cat = hybrid(window, knn, pop, cutoff, snapshot, fit_events=fit_events, **kwargs)
        assert set(tops["cat"].itemid) == set(tops["par"].itemid) == set(expected_items)
        assert cat.loc[91] == 1
        fitting[window.name] = fit_events
        return rec, tops, cat

    monkeypatch.setattr(train, "evaluate", check_evaluation)
    monkeypatch.setattr(train, "cf_plus_category", check_hybrid)
    restricted = train._run_training(cfg, output_dir=tmp_path)

    metrics = json.loads(restricted.with_suffix(".metrics.json").read_text())
    metadata = json.loads(restricted.with_suffix(".metadata.json").read_text())
    baseline_metadata = json.loads(baseline.with_suffix(".metadata.json").read_text())
    bundle = joblib.load(restricted)
    assert bundle["serve_kwargs"]["cat_test"].loc[91] == 1
    for name in ("holdout_sha256", "events_sha256", "properties_sha256", "property_snapshot_sha256",
                 "category_tree_sha256"):
        assert metadata["fingerprints"][name] == baseline_metadata["fingerprints"][name]
    for name, (cutoff, end) in bounds.items():
        phase = "final" if name == "test" else name
        actual = fitting[name]
        expected = events[(events.ts >= cfg["TRAIN_START"]) & (events.ts < cutoff)]
        pd.testing.assert_frame_equal(actual[events.columns], expected)
        assert metrics["windows"][name]["training_events"] == len(expected)
        assert metrics["windows"][name]["evaluation_events"] == ((events.ts >= cutoff) & (events.ts < end)).sum()
        assert metadata["training_windows"][phase] == {
            "effective_train_start": str(cfg["TRAIN_START"]), "train_cutoff": str(cutoff),
        }
        fingerprint = f"{phase}_fit_sha256"
        assert metadata["fingerprints"][fingerprint] == frame_sha256(actual)
        assert metadata["fingerprints"][fingerprint] != baseline_metadata["fingerprints"][fingerprint]
