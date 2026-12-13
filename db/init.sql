-- Run by the official PostgreSQL image only when its data directory is empty.
CREATE TABLE IF NOT EXISTS predictions (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    seed BIGINT NOT NULL,
    history BIGINT[] NOT NULL,
    recommendations BIGINT[] NOT NULL,
    model_version TEXT NOT NULL
);

CREATE DATABASE mlflow;