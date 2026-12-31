import pandas as pd
import pytest

from recs.data import load_properties
from recs.knowledge import OBSERVATION, RDF_TYPE, RR, SKOS, build_knowledge, load_knowledge


@pytest.fixture
def catalogue():
    properties = pd.DataFrame(
        [
            ("2015-05-10", 1, "categoryid", 10),
            ("2015-05-17", 1, "categoryid", 999),
            ("2015-05-24", 1, "categoryid", 20),
            ("2015-05-10", 2, "available", 0),
            ("2015-05-24", 2, "categoryid", 10),
            ("2015-05-24", 3, "available", 1),
            ("2015-05-10", 4, "categoryid", 999),
            ("2015-05-10", 5, "categoryid", 20),
        ],
        columns=OBSERVATION,
    )
    properties["ts"] = pd.to_datetime(properties["ts"])
    tree = pd.DataFrame({"categoryid": [10, 20], "parentid": [None, 10]})
    reviewed = properties.loc[properties["value"].eq(999)].assign(reason="category_not_in_taxonomy")
    return properties, tree, reviewed


def test_snapshot_preserves_cutoff_and_distinguishes_unresolved_from_missing(catalogue):
    properties, tree, reviewed = catalogue
    knowledge = build_knowledge(properties, tree, known_exclusions=reviewed)
    requested = [1, 2, 3, 4]

    before = knowledge.snapshot("2015-05-16", item_ids=requested)
    assert before.items.at[1, "categoryid"] == 10
    during = knowledge.snapshot("2015-05-17T02:00:00+02:00", item_ids=requested)
    assert during.cutoff == pd.Timestamp("2015-05-17")
    assert during.items.index.tolist() == [1, 2, 4]
    assert during.items["category_status"].to_dict() == {
        1: "unresolved", 2: "no_observation", 4: "unresolved",
    }
    assert during.items["categoryid"].isna().all()
    assert during.items.at[2, "available"] == 0
    assert pd.isna(during.items.at[1, "available"])
    assert f"<{RR}item/4> <{RDF_TYPE}> <{RR}Item> ." in during.rdf
    assert f"<{RR}cat/20> <{SKOS}broader> <{RR}cat/10> ." in during.rdf
    assert "categoryAsOf" not in during.rdf
    assert f"<{RR}cat/999>" not in during.rdf
    assert f"<{RR}item/3>" not in during.rdf
    assert f"<{RR}item/5>" not in during.rdf

    after = knowledge.snapshot("2015-05-24", item_ids=requested)
    assert after.items.at[1, "categoryid"] == 20
    assert after.items.at[1, "category_status"] == "resolved"
    assert after.items.at[3, "available"] == 1
    assert f"<{RR}item/1> <{RR}categoryAsOf> <{RR}cat/20> ." in after.rdf
    pd.testing.assert_frame_equal(knowledge.excluded_observations, reviewed.reset_index(drop=True))
    assert len(knowledge.properties) + len(reviewed) == len(properties)


def test_exceptions_match_full_observation_contents(catalogue):
    properties, tree, reviewed = catalogue
    # Even the same item, property and timestamp need a separate review if the value changes.
    changed = properties.assign(value=properties["value"].replace({999: 998}))
    with pytest.raises(ValueError, match=r"2 unexpected category references.*998"):
        build_knowledge(changed, tree, known_exclusions=reviewed)


def test_repeated_key_cannot_supply_a_snapshot_value(catalogue):
    properties, tree, reviewed = catalogue
    conflicting = properties.iloc[:1].assign(value=20)
    with pytest.raises(ValueError, match="Unexpected repeated property keys"):
        build_knowledge(pd.concat([properties, conflicting]), tree, known_exclusions=reviewed)


def test_load_knowledge_reports_stale_cache_without_overwriting_it(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cfg = {"RAW": raw, "PROCESSED": tmp_path / "processed", "KAGGLE_HANDLE": "unused",
           "KEEP_PROPERTIES": ["categoryid", "available"]}
    (raw / "category_tree.csv").write_text("categoryid,parentid\n10,\n20,10\n")
    (raw / "item_properties_part1.csv").write_text("timestamp,itemid,property,value\n1000,1,categoryid,10\n")
    part_two = raw / "item_properties_part2.csv"
    part_two.write_text("timestamp,itemid,property,value\n1000,1,available,0\n")
    load_properties(cfg)
    knowledge = load_knowledge(cfg)
    assert knowledge.snapshot("1970-01-01T00:00:01", item_ids=[1]).items.at[1, "available"] == 0

    part_two.write_text("timestamp,itemid,property,value\n1000,1,available,1\n")
    with pytest.raises(ValueError, match="Property cache does not match the source CSVs"):
        load_knowledge(cfg)
    assert load_properties(cfg)[0].loc[lambda rows: rows.prop.eq("available"), "value"].item() == 0
