import os

import pandas as pd
import pytest

from recs.config import load_config
from recs.knowledge import OBSERVATION, build_knowledge, load_knowledge
from recs.knowledge_release import DATASET, SNAPSHOT_CUTOFF, competency_results


@pytest.fixture(scope="module")
def catalogue():
    taxonomy = pd.DataFrame(
        [
            (1278, None), (578, 1278), (1338, 1278), (1374, 1278), (482, 1374), (917, 1374),
            (799, None), (596, 799), (1131, 799), (42, 1131), (1629, None), (424, None),
        ],
        columns=["categoryid", "parentid"],
    )
    observations = pd.DataFrame(
        [
            ("2015-08-09 03:00", 13169, "categoryid", 1629),
            ("2015-08-16 03:00", 13169, "categoryid", 424),
            ("2015-07-05 03:00", 126993, "categoryid", 596),
            ("2015-07-05 03:00", 126993, "available", 1),
            ("2015-07-05 03:00", 166861, "categoryid", 596),
            ("2015-08-16 03:00", 166861, "available", 1),
            ("2015-06-28 03:00", 191581, "categoryid", 596),
            ("2015-07-05 03:00", 191581, "available", 1),
            ("2015-06-14 03:00", 312904, "categoryid", 596),
            ("2015-07-05 03:00", 312904, "available", 0),
            ("2015-06-14 03:00", 355424, "categoryid", 1131),
            ("2015-07-05 03:00", 356024, "categoryid", 1131),
            ("2015-06-28 03:00", 436686, "categoryid", 1131),
            # Controls for unavailable-in-time and unresolved category membership.
            ("2015-07-12 03:00", 72, "categoryid", 596),
            ("2015-06-14 03:00", 100, "available", 0),
            ("2015-06-14 03:00", 10000, "categoryid", 596),
            ("2015-07-05 03:00", 10000, "categoryid", 999),
            ("2015-07-12 03:00", 10000, "categoryid", 596),
            ("2015-07-05 03:00", 1, "categoryid", 799),
            ("2015-07-05 03:00", 2, "categoryid", 799),
            ("2015-07-05 03:00", 3, "categoryid", 578),
            ("2015-07-05 03:00", 4, "categoryid", 42),
        ],
        columns=OBSERVATION,
    )
    observations["ts"] = pd.to_datetime(observations["ts"])
    exclusions = observations.loc[observations["value"].eq(999)].assign(reason="category_not_in_taxonomy")
    return build_knowledge(observations, taxonomy, known_exclusions=exclusions)


JULY_CUTOFF = SNAPSHOT_CUTOFF


@pytest.fixture(scope="module")
def notebook_answers(catalogue):
    return competency_results(catalogue)


def test_cq1_dated_category_lookup(catalogue, notebook_answers):
    assert notebook_answers["cq1"]["passed"]
    assert catalogue.category_at(13169, "2015-08-16T02:59:59Z") == (1629, "resolved")
    assert catalogue.category_at(13169, "2015-08-09T02:59:59Z") == (None, "no_observation")
    assert catalogue.category_at(10000, "2015-07-05T05:00:00+02:00") == (None, "unresolved")
    assert catalogue.category_at(10000, "2015-07-12T03:00:00Z") == (596, "resolved")
    assert catalogue.category_at(100, JULY_CUTOFF) == (None, "no_observation")


def test_cq2_strict_rdf_descendants(catalogue, notebook_answers):
    assert notebook_answers["cq2"]["passed"]
    assert catalogue.descendants(1374) == (482, 917)
    assert catalogue.descendants(482) == ()


def test_cq3_same_and_sibling_products(catalogue, notebook_answers):
    assert notebook_answers["cq3"]["passed"]
    assert catalogue.related_products(1, JULY_CUTOFF) == ((2,), ())
    assert catalogue.related_products(10000, JULY_CUTOFF) == ((), ())
    assert catalogue.related_products(72, JULY_CUTOFF) == ((), ())
    same, _ = catalogue.related_products(126993, "2015-07-12T03:00:00Z")
    assert same == (72, 10000, 166861, 191581, 312904)


def test_cq4_availability_states(catalogue, notebook_answers):
    assert notebook_answers["cq4"]["passed"]
    assert catalogue.category_availability(126993, "2015-08-16T03:00:00Z") == {
        "available": (126993, 166861, 191581), "unavailable": (312904,), "unknown": (72, 10000),
    }
    empty = {"available": (), "unavailable": (), "unknown": ()}
    assert catalogue.category_availability(10000, JULY_CUTOFF) == empty
    assert catalogue.category_availability(100, JULY_CUTOFF) == empty


@pytest.fixture(scope="module")
def retailrocket():
    if os.environ.get("RECS_TEST_RETAILROCKET") != "1":
        pytest.skip("Set RECS_TEST_RETAILROCKET=1 to check the full Retailrocket v2 catalogue.")
    cfg = load_config()
    cfg["KAGGLE_HANDLE"] = DATASET
    return competency_results(load_knowledge(cfg))


@pytest.mark.parametrize("question", ["cq1", "cq2", "cq3", "cq4"])
def test_retailrocket_notebook_answers(retailrocket, question):
    assert retailrocket[question]["passed"], retailrocket[question]
