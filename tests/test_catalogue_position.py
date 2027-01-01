"""Keep catalogue inference local to the model trained with those features."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from game_rules import NEWCOMER_RULES, WEALTHY
from valuation import position, pressure
from valuation.service import Evidence


def test_oriented_grades():
    t = {"x": 0, "y": 0, "c": "收藏纪念", "w": 3, "h": 4}
    cases = [
        t,
        dict(t, w=4, h=3),
        dict(t, w=2, h=1),
        dict(t, w=1, h=2),
        dict(t, q="Z"),
        dict(t, dashed=True),
        dict(t, region=True),
        dict(t, w=0),
        {"x": 0, "y": 0, "c": t["c"]},
        {"x": 0, "y": 0, "w": 3, "h": 4},
    ]
    before = deepcopy(cases)
    out = position.complete_grades(cases)
    assert [u.get("q") for u in out] == [
        "S",
        "S",
        "S",
        None,
        "Z",
        None,
        None,
        None,
        None,
        None,
    ]
    assert cases == before
    assert all("itemId" not in u and "price" not in u for u in out)
    assert position.complete_grades(out) == out


def test_inferred_grade_is_not_a_picture_receipt():
    from recognition.pictures import displayed_pictures

    known = {"x": 0, "y": 0, "w": 3, "h": 4, "q": "S", "c": "收藏纪念"}
    unknown = {k: v for k, v in known.items() if k != "q"}
    observed = [unknown]
    calibrated = position.complete_grades(observed)
    assert calibrated == [known] and "q" not in unknown
    identity = SimpleNamespace(boxes=[known], disputed=set(), locked=set())
    offers = [{"given": True}]
    assert not displayed_pictures(observed, identity, offers, "pub", False, {})
    assert displayed_pictures([known], identity, offers, "pub", False, {}) == [known]


def test_venue_inputs():
    tiles = [
        {"x": 0, "y": 0, "w": 3, "h": 4, "c": "收藏纪念"},
        {"x": 6, "y": 0, "w": 4, "h": 3, "c": "收藏纪念"},
    ]
    full = [dict(t, q="S") for t in tiles]
    e = Evidence.capture("CBA", tiles, {8205: 9}, (0, 0.0), confirmed=False)
    old_key = e.key
    q = [4000000, 4400000, 4700000, 5800000]
    hist = {"mean": 4900000}
    post = {"v": np.array([100000, 20000000]), "w": np.array([0.5, 0.5]), "_hist": hist}
    original = position.vector(hist["mean"], q, tiles, e.closed, e.facts)
    completed = position.vector(hist["mean"], q, full, e.closed, e.facts)
    assert not np.array_equal(original, completed)
    with np.load(pressure.MODEL_PATH, allow_pickle=False) as tables:
        for rules, prefix in [(WEALTHY, "wealthy"), (NEWCOMER_RULES, "newcomer")]:
            model = position.load(tables, prefix, rules.name)
            if rules == WEALTHY:
                assert model.schema == position.CATALOGUE_SCHEMA and model.n == 2233
                expected = completed
            else:
                assert model.schema == position.VISIBLE_SCHEMA and model.n == 650
                assert "newcomer_position_schema" not in tables
                expected = original
            assert model.estimate(expected) != model.estimate(
                original if rules == WEALTHY else completed
            )
            r = SimpleNamespace(
                position_model=model,
                final_evidence=e,
                rules=rules,
                bank=SimpleNamespace(pressure={"room": rules.name}),
                p=post,
            )
            info = {"hist": hist, "q": q}
            decision = position.bid_hist(r, info, post)
            assert info["positionCalibration"]["targetMean"] == model.estimate(expected)
            assert decision["mean"] == model.estimate(expected)
            assert e.key == old_key and [dict(t) for t in e.tiles] == tiles
            assert post["_hist"] is hist and hist["mean"] == 4900000
        # A mixed or future feature bundle must not silently change a venue.
        data = dict(tables)
        del data["wealthy_position_schema"]
        assert (
            position.load(data, "wealthy", WEALTHY.name).schema
            == position.VISIBLE_SCHEMA
        )
        for prefix, rules, value in [
            ("wealthy", WEALTHY, "future"),
            ("newcomer", NEWCOMER_RULES, position.CATALOGUE_SCHEMA),
        ]:
            data[prefix + "_position_schema"] = value
            try:
                position.load(data, prefix, rules.name)
            except ValueError:
                continue
            raise AssertionError("mismatched feature schema accepted")


if __name__ == "__main__":
    test_oriented_grades()
    test_inferred_grade_is_not_a_picture_receipt()
    test_venue_inputs()
    print(
        "PASS grade inference, orientation, evidence identity and venue-specific weights"
    )
