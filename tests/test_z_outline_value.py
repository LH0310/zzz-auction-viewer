"""A confirmed S makes the highest grade observable from the Z outline."""
from decision.information import quote
from decision.opponents import Ledger
from game_rules import WEALTHY
from refine import purchase_snapshot
from valuation.bank import Bank
from valuation.service import Evidence


def test_z_reveal_can_ignore_geometry_only_with_s_evidence():
    bank = Bank(room=WEALTHY.name)
    market = Ledger(WEALTHY).before("")
    for tiles, expected in [([], False), ([dict(x=0,y=0,w=1,h=2,q="S")], True)]:
        e = Evidence.capture("", tiles, {}, (0,0.))
        p = e.estimate(bank, (), market, 448, seed=259831)
        p.update(_paired=True, _drawSeed=259831, _menuPhase="lot")
        for k in (3005, 8001):
            quote(bank, k, p, 1, (1., .657, .825), 0)
        alt = p["_precision"][3005].get("_withoutOutline")
        assert bool(alt) == expected
        if expected:
            assert alt["pairedDelta"] == p["_precision"][8001]["pairedDelta"]


def test_choose_whole_policy_after_averaging_and_keep_priority_batches():
    menu = (1, (3005, 8001), (1., .657, .825), 0, "lot")
    def price(v):
        return (v, "test", dict(pairedDelta=v))
    batches = []
    for a, b in [(40000, 30000), (13746, 34140)]:
        full = price(a)
        full[2]["_withoutOutline"] = price(b)[2]
        batches.append({3005: full, 8001: price(b)})
    def offers():
        return purchase_snapshot({}, menu, batches)["_purchase"][1]
    cards = offers()
    assert cards[3005][0] == cards[8001][0] == 32070
    assert cards[3005][3] == [30000, 34140]
    assert cards[3005][2]["ignoredOutline"]
    batches.append({3005: (60000, "test", dict(pairedDelta=60000, _withoutOutline=price(31000)[2]))})
    assert offers()[3005][0] == 37915
    assert offers()[8001][0] == 32070
