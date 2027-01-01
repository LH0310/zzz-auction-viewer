"""True catalogue support for final position corrections, including pooled draws."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from decision import auction_edge as edge
from game_rules import NEWCOMER_RULES, WEALTHY
from reader import Reader
from valuation import position
from valuation.posterior import distribution, quantiles
from valuation.service import Evidence


def test_projection():
    values = np.array([1, 100, 200, 200, 600, 1000])
    weights = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.0])
    for target in [50, 100, 101, 175, 350, 560, 599, 600, 790]:
        v, p = position.reweight(values, weights, target)
        assert set(v) <= {100, 200, 600}
        assert abs(p @ v - min(600, max(100, target))) < 0.001
        assert (p >= 0).all() and np.isclose(p.sum(), 1.0)
        if 100 < target < 600:
            np.testing.assert_allclose(p[1] / p[2], 2 / 3)
            assert np.isclose(
                np.log(p[1] / 0.2) - np.log(p[0] / 0.1),
                (np.log(p[3] / 0.4) - np.log(p[1] / 0.2)) / 4,
            )
    np.testing.assert_array_equal(weights, np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.0]))
    for target in (1, 9999999):
        v, p = position.reweight([0, 10000000], [1.0, 1.0e-200], target)
        assert abs(p @ v - target) < 0.001
    for w in ([0.0, 0.0], [1.0, -1.0], [1.0, np.nan]):
        try:
            position.reweight([1, 2], w, 2)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid prior accepted")


def test_live():
    v = np.array([0, 3764450, 4060000, 4800000, 5450000, 6500000, 8000000])
    w = np.array([0.0, 0.1, 0.2, 0.3, 0.2, 0.1, 0.1])
    post = {"v": v, "w": w}
    hist = post["_hist"] = distribution(post)
    q = quantiles(v, w, (0.1, 0.25, 0.5, 0.9))
    evidence = Evidence.capture(
        "CBA", [{"x": 0, "y": 0, "w": 3, "h": 4, "c": "收藏纪念"}], {8205: 9}, (0, 0.0)
    )
    for rules in (WEALTHY, NEWCOMER_RULES):
        model = SimpleNamespace(room=rules.name, n=2222, estimate=lambda _: 4190709)
        market = SimpleNamespace(rules=rules, auction_edge=(np.zeros(8), 6, 6600000))
        r = SimpleNamespace(
            rules=rules,
            lastRound=4,
            position_model=model,
            bank=SimpleNamespace(pressure={"room": rules.name}),
            opponents=market,
            p=post,
            box=post.copy(),
            final_evidence=evidence,
            ocr=None,
            cover_cache=None,
        )
        info = {"hist": hist, "q": q, "spent": 42000}
        frozen = json.dumps(info)
        with (
            patch.object(position, "reweight", wraps=position.reweight) as solve,
            patch.object(edge, "evaluate", wraps=edge.evaluate) as quote,
        ):
            out = Reader.final_view(r, info)
            again = Reader.final_view(r, info)
            assert out == again and solve.call_count == 1
            assert quote.call_count == int(rules == WEALTHY)
            if rules == WEALTHY:
                a, b = quote.call_args.args[1:3]
                assert min(a) == 3764450 and set(a) <= set(v[w > 0])
                assert abs(a @ b - 4190709) < 0.001
                assert out["bidEdge"] == edge.evaluate(
                    market.auction_edge, a, b, 4, 4190709
                )
            assert out["positionCalibration"]["adjustedMean"] == 4190709
            assert not out["positionCalibration"]["supportLimited"]
            assert out["hist"] is hist and json.dumps(info) == frozen
            assert "_candidates" not in json.dumps(out)
            r.box = {
                "v": np.array([4400000, 4600000]),
                "w": np.array([0.5, 0.5]),
                "_hist": hist.copy(),
            }
            assert "positionCalibration" not in Reader.final_view(r, info)
            limited = Reader.final_view(r, dict(info, hist=r.box["_hist"]))
            assert limited["positionCalibration"]["supportLimited"]
            assert limited["positionCalibration"]["adjustedMean"] == 4400000
            assert solve.call_count == 2
            r.box = post
            r.audit = {"verified_subset": True}
            assert "positionCalibration" not in Reader.final_view(r, info)
        np.testing.assert_array_equal(post["w"], [0.0, 0.1, 0.2, 0.3, 0.2, 0.1, 0.1])


def test_exact_policy():
    # Splitting each weight into identical draws changes the implementation
    # path, but cannot change the price law, returns or chosen bid.
    rng = np.random.default_rng(156)
    for stage in (2, 3, 4):
        for _ in range(10):
            values = rng.integers(10000, 250000, 30).astype(float) * 50
            weights = rng.dirichlet(np.ones(len(values)))
            model = (rng.normal(size=8), 60, 16100000)
            mean = round(float(values @ weights))
            ref = edge.evaluate(model, values, weights, stage, mean)
            fast = edge.evaluate(
                model, np.repeat(values, 11), np.repeat(weights, 11) / 11, stage, mean
            )
            assert fast == ref, (fast, ref)


if __name__ == "__main__":
    test_exact_policy()
    test_projection()
    test_live()
    print(
        "PASS legal candidate reweighting, price support, final snapshot and venue isolation"
    )
