import json
import logging
import os
from tempfile import TemporaryDirectory

from dotenv import load_dotenv

from recs.config import load_config
from recs.logging_setup import setup_logging
from recs.quality import gate_passes, gate_settings
from recs.train import _run_training
from recs.window import HoldoutChangedError

logger = logging.getLogger(__name__)

def main():
    load_dotenv()
    setup_logging(
        level=os.environ.get("LOG_LEVEL", "INFO")
    )

    try:
        cfg = load_config()

        metric, threshold = gate_settings(cfg)

        logger.info("Starting model quality gate")

        with TemporaryDirectory(prefix="recs-gate-") as directory:

            artefact_path = _run_training(
                cfg=cfg,
                output_dir=directory,
            )

            metrics_path = artefact_path.with_suffix(
                ".metrics.json"
            )

            metadata_path = artefact_path.with_suffix(
                ".metadata.json"
            )

            with metrics_path.open(encoding="utf-8") as f:
                metrics = json.load(f)

            with metadata_path.open(encoding="utf-8") as f:
                metadata = json.load(f)

            selected_model = metadata["selected_model"]
            test_metrics = metrics["test"][selected_model]

            logger.info("Evaluated model: %s", selected_model)

            for name, value in test_metrics.items():
                logger.info("%s: %s", name, value)

            score = float(test_metrics[metric])

            if not gate_passes(score, threshold):
                logger.error(
                    "GATE FAIL: %s %.4f is below %.4f",
                    metric,
                    score,
                    threshold,
                )
                return 1

            logger.info(
                "GATE PASS: %s %.4f meets %.4f",
                metric,
                score,
                threshold,
            )

            return 0

    except HoldoutChangedError as e:
        logger.error("%s", e)
        return 2

    except Exception as e:
        logger.exception("Could not run quality gate: %s", e)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
