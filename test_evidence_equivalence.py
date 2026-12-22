"""Information equivalence and physical support on an open wealthy board."""

import numpy as np
from game_rules import WEALTHY
from reader import Reader
from valuation.bank import Bank
from valuation.layout_check import packed
from valuation.service import Evidence, canonical_facts, supported


def test_facts():
    def key(facts, tiles=()):
        return canonical_facts(facts, tiles)

    for f in [{8206: 1}, {8305: 200000}, {8105: 2}, {8504: 200000}]:
        assert key(f) == key({8001: "Z", **f})
        assert key(f) != key({8001: "S", **f})
    assert key({8206: 0}) != key({8206: 0, 8001: "Z"})
    assert key({8205: 3}) != key({8205: 3, 8001: "S"})
    assert key({8205: 3, 8206: 0}) == key({8205: 3, 8206: 0, 8001: "S"})
    assert key({8001: "Z"}, [dict(q="Z")]) == ()
    assert key({8001: "Z"}, []) != ()
    total = {8205: 3, 8304: 1000000}
    for f in (
        {8205: 3, 8503: 333333.33},
        {8304: 1000000, 8503: 333333.33},
        dict(total),
    ):
        assert key(f) == key(total)
    assert key({**total, 8503: 333333.34}) != key(total)
    counts = {8202: 4, 8203: 5, 8204: 8, 8205: 6, 8206: 1}
    assert key(counts) == key({8201: 24, **counts})
    assert key(counts) != key({8201: 25, **counts})


def test_closure():
    from valuation.service import represented

    # Highest S excludes Z, but Z absence alone never establishes S.
    base = {8001: "S", 8204: 13, 8202: 2, 8515: 157904.17, 8310: 287100}
    for k in (8105, 8206, 8305, 8504):
        assert canonical_facts({k: 0}, []) == ((8206, 0),)
        assert canonical_facts(base | {k: 0}, []) == canonical_facts(base, [])
        assert canonical_facts(base | {k: 1}, []) != canonical_facts(base, [])
        assert canonical_facts({k: 0, 8205: 1}, []) == canonical_facts(
            {8001: "S", 8205: 1}, []
        )
        assert canonical_facts({k: 0}, []) != canonical_facts({8001: "S"}, [])
    assert canonical_facts({8001: "A", 8304: 0, 8105: 0}, []) == ((8001, "A"),)
    # Unrelated point observations do not invalidate a confirmed grade.
    tiles = [dict(q="A", w=1, h=1), dict(q="S")]

    def closed(f):
        return canonical_facts(f, tiles, "CBA")

    assert closed({8204: 1, 8103: 1, 8202: 0}) == ()
    assert closed({8204: 2}) != ()
    assert closed({8502: 500}) == closed({8303: 500})
    assert closed({8502: 500, 8303: 550}) != closed({8303: 500})
    assert closed({8001: "S", 8201: 5}) == closed({8001: "S", 8205: 4})
    for f in (base, {8305: 0}, {8201: 5, 8502: 500, 8001: "S"}, {8204: 2, 8303: 550}):
        assert closed(dict(closed(f))) == closed(f)
    r = Reader()
    r.tiles = tiles
    r.facts = {8502: 500}
    r.key = Evidence.capture("CBA", tiles, r.facts, (0, 0)).key
    assert represented(8502, {8303}, r)
    assert not represented(8502, set(), r)


def test_distribution():
    # An anchor in row ten rules out boxes ending before cell 118.
    tiles = [
        dict(x=8, y=8, w=2, h=2, q="C", c="珠宝饰品"),
        dict(x=0, y=9, w=2, h=1, q="C", c="珠宝饰品"),
    ]
    b = Bank(room=WEALTHY.name)

    def ev(f):
        return Evidence.capture("", tiles, f, (0, 0), scene="2/buy")

    before = ev({8206: 1, 8309: 1200000})
    after = ev({8309: 1200000, 8001: "Z", 8206: 1})
    assert before.key == after.key
    for seed in (259831, 259832):
        a, c = [
            e.estimate(b, (), None, 896, seed=seed, recover=False)
            for e in (before, after)
        ]
        assert supported(a) and packed(a)
        assert (a["source"].area[a["w"] > 0] >= 118).all()
        for k in ("v", "w", "q"):
            assert np.array_equal(a[k], c[k])


def test_public_transition():
    r = Reader()
    r.check_venue("buy", 6000)
    r.check_venue("buy", 6000)
    r.hero = 5
    r.opponents = None
    r.lastRound = 2
    r.current = [dict(x=0, y=0, w=1, h=1, q="A")]
    r.phase = "buy"
    r.audit = dict(round=2, offers=[dict(id=8205, price=6000)])
    r.facts = {8206: 1}
    r.update(None)
    old, key = r.p, r.key
    assert old and key[-1] == "2/buy"
    r.phase = "pub"
    r.audit = dict(round=2, offers=[dict(id=8001, given=True)])
    for _ in range(2):
        r.record(8001, "Z")
    assert r.facts[8001] == "Z" and r.p is old
    view = r.update(None)
    assert r.key == key and r.p is old and r.audit["redundantFacts"] == [8001]
    assert "已知信息" in r.explain(view)["reason"]
    r.phase = "lot"
    r.audit = dict(round=2)
    r.update(None)
    assert r.p is old
    r.facts[8205] = 4
    r.update(None)
    assert r.key != key and r.p is not old and not Evidence.scene_from_key(r.key)


if __name__ == "__main__":
    test_facts()
    test_closure()
    test_distribution()
    test_public_transition()
    print(
        "PASS equivalent evidence, packed support, duplicate receipts and phase transitions"
    )
