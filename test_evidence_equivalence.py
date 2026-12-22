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


def test_category_equivalence():
    from decision.information import quote
    from selection_evidence import Reveal
    from valuation.service import represented

    # All six categories, including non-parallel subtotal/mean card IDs.
    for cat, total, mean in (
        ("战术装备",8306,8509), ("珠宝饰品",8307,8511), ("音像文件",8308,8512),
        ("收藏纪念",8309,8513), ("日用服饰",8310,8514), ("工业物资",8311,8510),
    ):
        counts = Reveal(counts=((cat,3),))
        assert canonical_facts({total:100000}, [], reveal=counts) == ((mean,33333.33),)
        for first, later in ((total,mean),(mean,total)):
            p = dict(categoryCounts=counts.counts,seen={first})
            assert quote(None,later,p)[0]==0 and p["_precision"][later]["known"]

    cat="收藏纪念"
    tiles = [dict(x=x,y=0,c=cat,w=1,h=1) for x in range(3)]
    revealed = Reveal((cat,),False,(cat,))
    def evidence(facts, reveal=revealed):
        return Evidence.capture("",tiles,facts,(0,0.),reveal=reveal)
    before = evidence({8513:580000})
    assert before.key == evidence({8309:1740000}).key == evidence({8309:1740000,8513:580000}).key
    assert before.key != evidence({8309:1740050,8513:580000}).key
    for unknown in (Reveal(), Reveal((cat,))):
        assert evidence({8513:580000},unknown).key != evidence({8309:1740000,8513:580000},unknown).key
    r=Reader()
    r.phase="pub"
    r.lastRound=3
    r.tiles=tiles
    r.key=before.key
    r.p=old={"seen":{8513},"completeCategories":(cat,)}
    r.facts={8513:580000}
    for _ in range(2):
        r.record(8309,1740000)
    assert r.facts[8309]==1740000 and r.p is old and 8309 in r.duplicates
    assert represented(8309,old["seen"],r)
    assert quote(None,8309,old)[0]==0 and old["_precision"][8309]["known"]


def test_frozen_group_route():
    from unittest.mock import patch

    bank = Bank(room=WEALTHY.name)
    facts = {8510:179595.45,8512:519091.67}
    for sig, calls in [(None, 2), (("importance", True), 2), (("E/joint-groups", False), 1)]:
        bank.stream_signature = sig
        with patch.object(bank, "_estimate", return_value=None) as estimate:
            bank.estimate([dict(x=0,y=0,w=1,h=1)], facts)
            assert estimate.call_count == calls
            assert estimate.call_args.kwargs["groups"]


def test_sparse_mean_stream():
    from box_stream import Routes, signature, opening_budget, stream_budget, route_check
    tiles = [dict(x=0, y=0, w=2, h=1)]
    e = Evidence.capture("", tiles, {8510:179595.45, 8512:519091.67}, (0, 0.))
    assert opening_budget(e, WEALTHY.name) == stream_budget(e, WEALTHY.name) >= 896
    for facts in ({8510:179595.45}, {8510:200000, 8516:100000}, {8510:200000, 8309:1740000}):
        e = Evidence.capture("", tiles, facts, (0, 0.))
        assert opening_budget(e, WEALTHY.name) == 224
    base = dict(completeCategories=["收藏纪念"], categoryWeighted=True, catalogueChecked=[8510,8512])
    ordered = signature(dict(base, solver="importance", ordered=True))
    grouped = signature(dict(base, solver="joint-groups", empirical=True))
    routes = Routes(ordered, WEALTHY.name, None, ordered[2])
    def add(sig, value):
        part = (sig, np.full(120, value), np.full(120, 1/120), 1/120, 1/10,
                np.zeros((5, 120), dtype=np.uint8))
        assert routes.add(part, {8513:value}, 896)
    for _ in range(3):
        add(grouped, 100)
    assert routes.selected is None
    add(grouped, 100)
    assert routes.selected == grouped
    for _ in range(4):
        add(ordered, 200)
    add(grouped, 100)
    assert routes.selected == ordered
    for key, v in [(grouped,100), (ordered,200)]:
        assert np.all(routes.pools[key].snapshot()["v"] == v)
        assert all(q[8513] == v for q in routes.quotes[key])
    for k, v in [(0,"other"), (2,()), (3,False), (5,()), (8,True), (-1,True)]:
        bad = list(grouped)
        bad[k] = v
        assert route_check(tuple(bad), ordered, ordered[2])[1]
    assert route_check(ordered, grouped, ordered[2])[1]  # no empirical downgrade
    for solver in ("conditional/mass-smc", "importance/mass-dp", "sampled-membership"):
        other = ("E/"+solver, *ordered[1:])
        assert route_check(grouped, other, other[2]) == (False,None)
        routes = Routes(grouped, WEALTHY.name, None, grouped[2])
        for _ in range(3):
            add(other, 200)
        assert routes.selected is None
        add(other, 200)
        assert routes.selected == other
        for _ in range(5):
            add(grouped, 100)
        assert routes.selected == other


def test_replicated_solver_preference():
    from box_stream import Routes, signature
    initial = signature(dict(solver="importance/mass-smc", ordered=True, empirical=True))
    alternate = ("E/conditional/mass-smc", *initial[1:])
    routes = Routes(initial, WEALTHY.name, None)
    def add(key):
        part = (key, np.ones(120), np.full(120, 1/120), 1/120, 1/10,
                np.zeros((5,120), dtype=np.uint8), {"logEvidence": 0.0})
        assert routes.add(part, {}, 896)
    for _ in range(15):
        add(alternate)
    for _ in range(5):
        add(initial)
    assert routes.selected == alternate
    for _ in range(11):
        add(initial)
    assert routes.selected == initial and routes.switches == 1


def test_zero_area_pivot():
    # Open board with grade points, zero four-cell mean, positive six-cell
    # mean, and a category total implying two pieces. No settlement inputs.
    tiles = [dict(x=x,y=y,q=q,**({"c":c} if c else {})) for x,y,q,c in
             [(0,5,"S","日用服饰"),(10,6,"S",None),(1,7,"B",None),(4,7,"C",None),
              (0,1,"A","珠宝饰品"),(5,1,"A","工业物资"),(4,6,"A","珠宝饰品")]]
    tiles += [dict(x=5,y=0,q="C",w=2,h=1,c="工业物资"),dict(x=9,y=0,q="S",w=2,h=1,c="珠宝饰品"),
              dict(x=7,y=4,q="A",w=1,h=1),dict(x=0,y=6,q="C",w=1,h=1,c="工业物资"),
              dict(x=7,y=6,q="A",w=2,h=1,c="珠宝饰品")]
    facts = {8203:2,8204:14,8518:0,8519:96678.57,8401:1100000,8105:2,8512:154000,8308:308000}
    ev = Evidence.capture("", tiles, facts, (0,0.), confirmed=False)
    p = ev.estimate(Bank(room=WEALTHY.name), [], None, 896, seed=3000001, recover=False)
    assert supported(p)
    bank, live = p["source"], p["w"]>0
    assert not np.any(bank.a[live]==4)
    for k,v in facts.items():
        if k == 8401:
            assert np.all(np.any((bank.q==bank.q.max(1)[:,None])[live] & (bank.v[live]==v),axis=1))
        else:
            assert np.all(abs(bank.signal(k)[live]-v)<.00501)


if __name__ == "__main__":
    test_zero_area_pivot()
    test_replicated_solver_preference()
    test_sparse_mean_stream()
    test_frozen_group_route()
    test_category_equivalence()
    test_facts()
    test_closure()
    test_distribution()
    test_public_transition()
    print(
        "PASS equivalent evidence, packed support, duplicate receipts and phase transitions"
    )
