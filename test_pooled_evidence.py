"""Comparable size-mean proposals, independent receipts and Ye transitions."""

import json
from math import log
from types import SimpleNamespace

import numpy as np
from box_stream import Mixture, Routes, extract, signature
from game_rules import CATS, WEALTHY
from peer import encode, pack, unpack
from refine import purchase_snapshot
from selection_evidence import SkillReveals
from valuation.conditioned import stratify_counts


def batch(x, weight, control=True):
    p = {
        "solver": "conditional",
        "ordered": True,
        "v": np.full(240, x),
        "w": np.ones(240) / 240,
        "source": SimpleNamespace(n=np.zeros((5, 240), int)),
        "ess": 240,
        "layouts": 20,
        "logEvidence": log(weight) - 500,
        "sizeGuide": {"sampler": "smc"},
    }
    if control:
        p.update(_control=p["w"].copy(), hybridKind="residual")
    return extract(p)


def test_pool():
    parts = [batch(x, w) for x, w in [(10000, 2), (20000, 1), (30000, 7)]]
    for order in [parts, parts[::-1]]:
        m = Mixture(WEALTHY.name, None)
        for i, part in enumerate(order):
            roundtrip, _ = unpack(json.loads(encode(pack((part, {})))), ())
            m.add(roundtrip)
            if i == 1:
                snap = m.snapshot()
                prev = snap["w"].copy()
        z = m.snapshot()
        np.testing.assert_allclose(z["w"], [0.2, 0.1, 0.7])
        np.testing.assert_allclose(z["_control"], z["w"])
        assert np.array_equal(prev, snap["w"])
        assert z["layouts"] == round(20 / 0.54) and z["ess"] == round(240 / 0.54)
        assert (
            z["progress"]["maxBatchShare"] == 0.7 and z["progress"]["weightESS"] == 1.85
        )
    for control in (True, False):
        payload = json.loads(encode(pack((batch(15000, 1, control), {}))))
        assert unpack(payload, ())[0][-1]["logEvidence"] == -500
        for bad in [payload[:-1], payload[:-1] + [{"logEvidence": float("nan")}]]:
            try:
                unpack(bad, ())
            except ValueError:
                pass
            else:
                raise AssertionError("unverified evidence")
    sig = signature({"solver": "conditional", "ordered": True})
    routes = Routes(sig, WEALTHY.name, None)
    menu = (2, (2605,), (), 0, "buy")
    for part in parts:
        assert routes.add((sig, *part[1:-1]), {}, 896)
        assert routes.add(part, {2605: (int(part[1][0]), "ok", None)}, 896)
    assert len(routes.pools) == 2
    rows = routes.quotes[parts[0][0]]
    assert purchase_snapshot({}, menu, rows)["_purchase"][1][2605][0] == 25000
    from box_stream import resume_quotes

    old = (2, (2605,), (0.5, 0.5, 0.5), 0, "buy")
    new = (2, (2605,), (0.5, 0.0, 0.5), 0, "buy")
    for row in rows:
        v, _, meta = row[2605]
        meta["_rushDelta"] = v * 2
    resumed = resume_quotes(old, new, routes.quotes)[parts[0][0]]
    quote = purchase_snapshot({}, new, resumed)["_purchase"][1][2605]
    assert quote[0] == 50000 and "_logEvidence" not in quote[2]


def test_valid_mass():
    from valuation.bank import Bank

    bank = Bank(np.zeros((24, 1), dtype=int))
    from valuation.constraints import Plan

    plan = Plan({})
    plan.likelihood = lambda bank, final: np.repeat([1.0, 0.0], 12)
    weights = np.repeat([3.0, 11.0], 12)
    plain = bank.evaluate([], plan, weights)
    combined = bank.evaluate([], plan, weights, log_partition=log(0.5))
    assert "logEvidence" not in plain
    assert np.isclose(combined["logEvidence"], log(1.5))
    np.testing.assert_array_equal(combined["w"], plain["w"])


def test_counts():
    choices = [(0, (1,), 0, 1), (1, (1, 1), 0, 1), (2, (1,), 0, 1)]
    prob = stratify_counts(choices, np.array([0.6, 1e-10, 0.4 - 1e-10]), 100)
    assert [len(s) for _, s, _, _ in choices] == [1, 1, 2]
    assert np.isclose(prob.sum(), 1) and prob[2] >= 0.01
    assert np.isclose(prob[0] / prob[1], 1.5)
    for offset in [0.001, 0.5, 0.999]:
        idx = np.searchsorted(prob.cumsum(), (np.arange(100) + offset) / 100)
        assert 2 in idx


def test_reveals():
    a = {"x": 0, "y": 0, "c": CATS[0]}
    b = {"x": 2, "y": 0, "c": CATS[1]}
    aa = dict(a, w=2, h=1, q="A")
    bb = dict(b, w=1, h=1, q="S")

    def start():
        s = SkillReveals()
        s.observe(5, 1, "lot", [a, b], fresh=True, raw=[a, b])
        return s

    def see(s, tiles, rd=2, raw=None, **kw):
        return s.observe(
            5,
            rd,
            "buy",
            tiles,
            fresh=True,
            raw=tiles.copy() if raw is None else raw,
            **kw,
        ).categories

    s = start()
    assert not see(s, [aa, b])
    assert not see(s, [a, b])
    assert not see(s, [aa, b])
    assert see(s, [aa, b]) == (a["c"],)
    s = start()
    assert not see(s, [aa, b], raw=[])
    raw = [aa, b]
    assert not see(s, raw, raw=raw) and not see(s, raw, raw=raw)
    assert see(s, raw) == (a["c"],)
    assert see(s, [aa, bb], 3) == (a["c"],)
    assert see(s, [aa, bb], 3) == tuple(sorted((a["c"], b["c"])))
    assert see(s, [aa, b], 3) == (a["c"],)
    assert see(s, [aa, bb], 3) == (a["c"],)
    for tiles, kw in [
        ([aa, bb], {}),
        ([aa, b], {"purchased": True}),
        ([dict(aa, x=3), b], {}),
        ([dict(aa, dashed=True), b], {}),
        ([aa, b], {"receipts": [("buy", 2, 2601)]}),
        ([a, b], {}),
        ([aa, b], {"reliable": False}),
    ]:
        s = start()
        for _ in range(3):
            assert not see(s, tiles, **kw)
    for prior in (dict(a, q="C"), {"c": a["c"]}, dict(a, region=True), aa):
        s = SkillReveals()
        s.observe(5, 1, "lot", [prior], fresh=True, raw=[prior])
        for _ in range(3):
            assert not see(s, [aa])
    s = start()
    for _ in range(3):
        assert not see(s, [aa, b], 3)


if __name__ == "__main__":
    test_pool()
    test_valid_mass()
    test_counts()
    test_reveals()
    print("pooled weights, peer transport, count strata and Ye reveals OK")
