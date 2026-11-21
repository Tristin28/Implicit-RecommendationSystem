"""Store prediction requests and outputs in PostgreSQL (Session 4, Stage 10)."""
import logging
import os

import psycopg

logger = logging.getLogger(__name__)

INSERT_SQL = """
                INSERT INTO predictions (seed, history, recommendations, model_version)
                VALUES (%s, %s, %s, %s)
            """

def save_prediction(seed: int, history: list[int], recommendations: list[int], model_version: str) -> None:
    url = os.environ.get("DATABASE_URL")
    if not url:
        logger.debug("DATABASE_URL is not set; prediction was not stored")
        return

    try:
        with psycopg.connect(url) as conn:
            conn.execute(
                INSERT_SQL,
                (
                    int(seed),
                    [int(item) for item in history],
                    [int(item) for item in recommendations],
                    model_version,
                ),
            )
    except psycopg.Error:
        # Match Session 4's fail-open policy: prediction is returned even if DB is down.
        logger.exception("Could not store prediction")
