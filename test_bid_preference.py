"""The user's risk budget changes only the terminal recommendation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from adaptive import preferences
from decision.bid_preference import LABELS, apply, limit
from game_rules import NEWCOMER_RULES, PUBLIC, WEALTHY
from reader import Reader


def test_persistence():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "prefs.json"
        for mode in [*LABELS, None, [], "unknown"]:
            path.write_text(json.dumps(dict(bidPreference=mode, sampling="smooth")))
            p = preferences(path)
            assert p["sampling"] == "smooth"
            assert p["bidPreference"] == (mode if mode in list(LABELS) else "return")


def test_risk_budget():
    for rules in (PUBLIC, NEWCOMER_RULES, WEALTHY):
        for i in range(1, 10):
            cap = rules.start + i * rules.increment
            v = [rules.start, 2 * cap - rules.start]
            quotes = [limit(cap, m, rules, v, [1, 1]) for m in LABELS]
            assert cap == quotes[0] >= quotes[1] >= quotes[2] >= rules.start
            assert all((p - rules.start) % rules.increment == 0 for p in quotes)
            assert limit(cap, "steady", rules, [cap, cap], [1, 2]) == cap
            assert limit(cap, "steady", rules, v, [0, 1]) == cap
            assert limit(0, "steady", rules, v, [1, 1]) == 0
    assert limit(600000, "steady", WEALTHY, [0, 2000000], [0.65, 0.35]) == 0
    reader = SimpleNamespace(rules=WEALTHY, bid_preference="steady")
    assert (
        apply(reader, {}, {"_candidates": ([0, 2000000], [0.65, 0.35])}, None, 600000)
        == 0
    )


def test_switch_on_same_box():
    hist = dict(
        mean=5100000, step=1000000, start=0, mass=[0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0.5]
    )
    info = dict(phase="bid", q=[600000, 600000, 600000, 9600000], hist=hist)
    post = dict(_hist=hist, v=np.array([600000, 9600000]), w=np.array([0.5, 0.5]))
    reader = SimpleNamespace(box=post, rules=WEALTHY, opponents=None, lastRound=4)
    results = []
    for mode in [*LABELS, "return"]:
        reader.bid_preference = mode
        result = Reader.final_view(reader, info)
        results.append(result["cap"])
        assert result["hist"] is hist and result["q"] == info["q"]
        if mode == "return":
            assert "bidPreference" not in result
        else:
            assert result["bidPreference"]["base"] == 5100000
            assert LABELS[mode] in result["reason"]
    assert results[0] == results[-1] == 5100000
    assert results[0] > results[1] > results[2]
    assert "bidPreference" not in info


def test_dominant_batch():
    reader = SimpleNamespace(
        box=None, p=None, rules=WEALTHY, opponents=None, lastRound=2, key=("same",)
    )

    def quote(value, share, n=269):
        info = dict(
            phase="bid",
            hist=dict(mean=value, mass=[1.0], step=10000, start=value-5000),
            progress=dict(batches=n, maxBatchShare=share, stable=False),
        )
        return Reader.final_view(reader, info)

    assert quote(9100000, 0.16924, 266)["cap"] == 9100000
    for share in (0.69447, 0.67369):
        held = quote(9600000, share)
        assert held["cap"] == 9100000 and held["hist"]["mean"] == 9600000
        assert held["heldRaise"] == dict(proposed=9600000, held=9100000)
        assert "暂不上调" in held["samplingWarning"]
    assert quote(8600000, 0.68)["cap"] == 8600000
    assert quote(9600000, 0.68)["cap"] == 8600000
    assert quote(9600000, 0.65)["cap"] == 9600000
    assert quote(0, 0.70)["cap"] == 0
    assert quote(9100000, 0.75)["cap"] == 0
    reader.key = ("new clue",)
    assert quote(9600000, 0.78)["cap"] == 9600000
    reader.bid_preference = "balanced"
    assert quote(10100000, 0.78)["cap"] == 10100000
    assert quote(10600000, 0.8)["bidPreference"]["cap"] == 10100000


if __name__ == "__main__":
    test_dominant_batch()
    test_persistence()
    test_risk_budget()
    test_switch_on_same_box()
