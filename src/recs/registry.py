
"""Manage model registration, aliases and model cards."""

import argparse
import logging
import os
import re
from pathlib import Path

import mlflow
from dotenv import load_dotenv
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from recs.config import load_config
from recs.logging_setup import setup_logging


logger = logging.getLogger(__name__)


def check_eligibility(client, cfg, run_id):
    """Verify that a training run is eligible for registration."""

    run = client.get_run(run_id)
    tags = run.data.tags

    # Check that training completed successfully.
    if run.info.status != "FINISHED":
        raise ValueError("Training run did not finish successfully.")

    # Only production training runs are eligible.
    experiment = client.get_experiment_by_name(
        cfg["MLFLOW_EXPERIMENT"]
    )

    if (
        experiment is None
        or run.info.experiment_id != experiment.experiment_id
    ):
        raise ValueError("Run is not from the production experiment.")

    # Check the quality gate.
    if tags.get("gate_passed") != "true":
        raise ValueError("Model failed the quality gate.")

    # Check that the recorded gate matches the current policy.
    if tags.get("gate_metric") != cfg["GATE_METRIC"]:
        raise ValueError("Gate metric does not match configuration.")

    if float(tags.get("gate_threshold", "nan")) != float(
        cfg["GATE_THRESHOLD"]
    ):
        raise ValueError("Gate threshold does not match configuration.")

    # Check Git lineage.
    if tags.get("git_dirty") != "false":
        raise ValueError("Training used uncommitted or unknown code.")

    commit = tags.get("git_commit", "")

    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Missing or invalid Git commit SHA.")

    # Check the frozen holdout.
    if tags.get("holdout_sha256") != cfg["HOLDOUT_SHA256"]:
        raise ValueError("Holdout fingerprint does not match.")

    # Check that the model has been logged.
    model_uri = tags.get("model_uri", "")

    if not model_uri.startswith("models:/m-"):
        raise ValueError("Missing or invalid logged model URI.")

    model_id = model_uri.removeprefix("models:/")
    logged_model = client.get_logged_model(model_id)

    if logged_model.source_run_id != run_id:
        raise ValueError("Logged model belongs to a different run.")

    if logged_model.status.value != "READY":
        raise ValueError("Logged model is not ready.")

    return run


def register(client, cfg, run_id):
    """Register an eligible training run as a model version."""

    run = check_eligibility(client, cfg, run_id)

    name = cfg["MLFLOW_MODEL_NAME"]
    model_uri = run.data.tags["model_uri"]

    # Avoid registering the same training run repeatedly.
    versions = client.search_model_versions(
        filter_string=f"name = '{name}'"
    )

    for version in versions:
        if version.run_id == run_id:
            logger.info(
                "Run already registered as %s version %s",
                name,
                version.version,
            )
            return version

    version = mlflow.register_model(
        model_uri=model_uri,
        name=name,
    )

    logger.info(
        "Registered run %s as %s version %s",
        run_id,
        name,
        version.version,
    )

    return version


def assign_alias(client, cfg, alias, version):
    """Assign an alias to an eligible registered version."""

    name = cfg["MLFLOW_MODEL_NAME"]

    registered_version = client.get_model_version(
        name=name,
        version=str(version),
    )

    if registered_version.status != "READY":
        raise ValueError("Registered model version is not ready.")

    # Recheck eligibility before promoting a model.
    check_eligibility(client, cfg, registered_version.run_id)

    client.set_registered_model_alias(
        name=name,
        alias=alias,
        version=str(version),
    )

    logger.info(
        "%s@%s now points to version %s",
        name,
        alias,
        version,
    )


def show(client, cfg):
    """Display registered versions and their training information."""

    name = cfg["MLFLOW_MODEL_NAME"]

    versions = client.search_model_versions(
        filter_string=f"name = '{name}'"
    )

    if not versions:
        print("No model versions registered.")
        return

    registered_model = client.get_registered_model(name)

    for version in sorted(
        versions, key=lambda v: int(v.version)
    ):
        run = client.get_run(version.run_id)

        aliases = [
            alias
            for alias, number in registered_model.aliases.items()
            if str(number) == str(version.version)
        ]

        print(f"\nVersion: {version.version}")
        print(f"Run ID: {version.run_id}")
        print(f"Status: {version.status}")
        print(f"Aliases: {', '.join(aliases) or 'None'}")
        print(f"Gate passed: {run.data.tags.get('gate_passed')}")
        print(f"Git commit: {run.data.tags.get('git_commit')}")

        for key, value in run.data.metrics.items():
            if key.startswith("test/") and key.endswith(
                ("/recall_20", "/ndcg_20")
            ):
                print(f"{key}: {value:.6f}")


def attach_card(client, cfg, version, path):
    """Attach a Markdown model card to a registered version."""

    description = Path(path).read_text(encoding="utf-8")

    if not description.strip():
        raise ValueError("Model card is empty.")

    client.update_model_version(
        name=cfg["MLFLOW_MODEL_NAME"],
        version=str(version),
        description=description,
    )

    logger.info("Model card attached to version %s", version)


def main(argv=None):
    """Command-line interface for registry management."""

    parser = argparse.ArgumentParser(
        description="Manage the Retailrocket model registry."
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    register_parser = commands.add_parser("register")
    register_parser.add_argument("--run-id", required=True)

    alias_parser = commands.add_parser("alias")
    alias_parser.add_argument("name")
    alias_parser.add_argument("version", type=int)

    commands.add_parser("show")

    card_parser = commands.add_parser("card")
    card_parser.add_argument("version", type=int)
    card_parser.add_argument("path")

    args = parser.parse_args(argv)

    load_dotenv()
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))

    cfg = load_config()
    uri = cfg["MLFLOW_TRACKING_URI"]

    if not uri or uri.lower() == "none":
        logger.error("Registry requires an enabled MLflow server.")
        return 1

    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)

    client = MlflowClient()

    try:
        if args.command == "register":
            register(client, cfg, args.run_id)

        elif args.command == "alias":
            assign_alias(client, cfg, args.name, args.version)

        elif args.command == "show":
            show(client, cfg)

        elif args.command == "card":
            attach_card(client, cfg, args.version, args.path)

    except (ValueError, MlflowException, OSError) as exc:
        logger.error("%s", exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
