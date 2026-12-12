import logging
import os

import pandas as pd
import pandera.pandas as pa
from dotenv import load_dotenv

from recs.config import load_config
from recs.data import load_events, load_properties, load_category_tree
from recs.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def timestamp_column():
    return pa.Column(
        checks=pa.Check(
            lambda s: pd.api.types.is_datetime64_dtype(s.dtype),
            name="valid_datetime_dtype",
        )
    )


EVENT_SCHEMA = pa.DataFrameSchema(
    {
        "ts": timestamp_column(),
        "visitor": pa.Column("int32", pa.Check.ge(0)),
        "ev": pa.Column("int8", pa.Check.isin([0, 1, 2])),
        "itemid": pa.Column(
            "int32",
            [pa.Check.ge(0), pa.Check.lt(2**20)],
        ),
        "order_id": pa.Column(
            pd.Int32Dtype(),
            pa.Check.ge(0),
            nullable=True,
        ),
    },
    checks=[
        pa.Check(lambda df: not df.empty, name="non_empty"),
        pa.Check(
            lambda df: df["ts"].is_monotonic_increasing,
            name="chronological_order",
        ),
    ],
    unique=["ts", "visitor", "ev", "itemid"],
    strict=True,
)


PROPERTY_SCHEMA = pa.DataFrameSchema(
    {
        "ts": timestamp_column(),
        "itemid": pa.Column("int32", pa.Check.ge(0)),
        "prop": pa.Column(
            "category",
            pa.Check.isin(["categoryid", "available"]),
        ),
        "value": pa.Column("int32", pa.Check.ge(0)),
    },
    checks=[
        pa.Check(lambda df: not df.empty, name="non_empty"),
        pa.Check(
            lambda df: df["ts"].is_monotonic_increasing,
            name="chronological_order",
        ),
        pa.Check(
            lambda df: df.loc[
                df["prop"] == "available", "value"
            ].isin([0, 1]).all(),
            name="binary_availability",
        ),
    ],
    strict=True,
)


CATEGORY_SCHEMA = pa.DataFrameSchema(
    {
        "categoryid": pa.Column(
            "int32",
            pa.Check.ge(0),
            unique=True,
        ),
        "parentid": pa.Column(
            "float64",
            [
                pa.Check.ge(0),
                pa.Check(lambda s: s.mod(1).eq(0)),
            ],
            nullable=True,
        ),
    },
    checks=pa.Check(lambda df: not df.empty, name="non_empty"),
    strict=True,
)

def validate_frame(df, schema):
    return schema.validate(df, lazy=True)

def check_split(train, holdout, holdout_start, holdout_end):
    problems = []

    if train.empty:
        problems.append("Training data is empty.")

    if holdout.empty:
        problems.append("Holdout data is empty.")

    future = int((train["ts"] >= holdout_start).sum())

    if future:
        problems.append(
            f"{future} training events occur on or after holdout_start."
        )

    early = int((holdout["ts"] < holdout_start).sum())

    if early:
        problems.append(
            f"{early} holdout events occur before holdout_start."
        )

    late = int((holdout["ts"] >= holdout_end).sum())

    if late:
        problems.append(
            f"{late} holdout events occur on or after holdout_end."
        )

    if not train.empty and not holdout.empty:
        if train["ts"].max() >= holdout["ts"].min():
            keys = ["ts", "visitor", "ev", "itemid"]

            shared = len(
                train[keys].merge(
                    holdout[keys],
                    on=keys,
                    how="inner",
                )
            )

            if shared:
                problems.append(
                    f"{shared} events appear in both datasets."
                )

    return problems

def main():
    load_dotenv()
    setup_logging(level=os.environ.get("LOG_LEVEL", "INFO"))

    try:
        cfg = load_config()

        secret = os.environ.get("RETAILROCKET_PSEUDONYM_KEY")

        if not secret:
            raise ValueError(
                "RETAILROCKET_PSEUDONYM_KEY must be set."
            )

        cfg["PSEUDONYM_KEY"] = secret.encode()
        del secret

        logger.info("Loading datasets for validation")

        ev, _ = load_events(cfg)
        props, _ = load_properties(cfg)
        tree = load_category_tree(cfg)

        datasets = [
            ("Events", ev, EVENT_SCHEMA),
            ("Item properties", props, PROPERTY_SCHEMA),
            ("Category tree", tree, CATEGORY_SCHEMA),
        ]

        failed = False

        for name, df, schema in datasets:
            try:
                validate_frame(df, schema)
                logger.info("%s: %d rows valid", name, len(df))

            except pa.errors.SchemaErrors as err:
                failed = True

                logger.error(
                    "%s failed validation:\n%s",
                    name,
                    err.failure_cases.head(20).to_string(),
                )

        if failed:
            raise SystemExit(1)

        valid_start = cfg["VALID_START"]
        test_start = cfg["TEST_START"]
        data_end = cfg["DATA_END"]

        if not valid_start < test_start < data_end:
            raise ValueError("Invalid temporal window configuration.")

        validation_train = ev[ev.ts < valid_start]

        validation = ev[
            (ev.ts >= valid_start) & (ev.ts < test_start)
        ]

        test_train = ev[ev.ts < test_start]

        holdout = ev[
            (ev.ts >= test_start) & (ev.ts < data_end)
        ]

        splits = [
            (
                "Validation split",
                validation_train,
                validation,
                valid_start,
                test_start,
            ),
            (
                "Test split",
                test_train,
                holdout,
                test_start,
                data_end,
            ),
        ]

        for name, train, evaluation, start, end in splits:
            problems = check_split(
                train, evaluation, start, end
            )

            if problems:
                failed = True

                for problem in problems:
                    logger.error("%s: %s", name, problem)

            else:
                logger.info("%s passed", name)

        if failed:
            raise SystemExit(1)

        logger.info("All data validation checks passed.")

    except Exception as e:
        logger.exception("Data validation failed: %s", e)
        raise SystemExit(1)


if __name__ == "__main__":
    main()