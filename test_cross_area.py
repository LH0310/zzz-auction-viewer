"""Conditional area probabilities and crossed means on an open board."""

import numpy as np
from game_rules import ITEMS, WEALTHY
from valuation.bank import Bank
from valuation.constraints import Plan
from valuation.group_search import AREA, EMPTY, GRADE, cross_area, fill_area
from valuation.service import supported


def test_area_mass():
    rng = np.random.default_rng(773)
    group = GRADE == "A"
    one, two = [np.flatnonzero(group & (AREA == s))[0] for s in (1, 2)]
    pool = np.array([one, two])
    rate = np.zeros(EMPTY + 1)
    rate[pool] = (2, 3)
    ids = np.array([[one], [two], [EMPTY]])
    args = ids, np.ones(3), group, pool, rate, 3
    out, w = fill_area(*args, None, rng)
    assert np.all(AREA[out].sum(1) == 3)
    assert np.allclose(w * np.exp(5), [3 + 2, 2, 6 + 8 / 6])
    out, w = fill_area(*args, 2, rng)
    assert np.allclose(w * np.exp(5), [3, 2, 6])
    assert np.all((out != EMPTY).sum(1) == 2)
    assert np.all(AREA[out].sum(1) == 3)
    assert fill_area(*args, 4, rng) is None
    out, w = fill_area(ids, np.ones(3), group, pool[:0], rate, 2, None, rng)
    assert out.tolist() == [[two]] and w.tolist() == [1.0]


def test_crossed():
    tiles = [
        dict(x=x, y=y, c=c, **({"q": q} if q else {}))
        for x, y, c, q in [
            (9, 0, "日用服饰", "A"),
            (11, 1, "工业物资", "A"),
            (11, 3, "珠宝饰品", "A"),
            (4, 7, "珠宝饰品", "C"),
            (11, 2, "日用服饰", ""),
            (7, 0, "珠宝饰品", ""),
            (0, 6, "珠宝饰品", ""),
            (8, 6, "珠宝饰品", ""),
        ]
    ]
    facts = {8103: 35, 8511: 34814.29, 8513: 618750}
    assert not cross_area(Plan({**facts, 8002: 50000}))
    assert not cross_area(Plan({8103: 35, 8511: 34814.29}))
    bank = Bank(room=WEALTHY.name)
    for added in [{}, {8515: 24978.57, 8106: 2, 8202: 6, 8302: 74100}]:
        facts.update(added)
        p = bank.estimate(tiles, facts, samples=896, seed=3000001)
        assert supported(p) and p["solver"] == "joint-groups"
        assert p["layoutApproximation"] and p["ess"] > 30
        assert np.all(Plan(facts).likelihood(p["source"], final=True)[p["w"] > 0] > 0)


if __name__ == "__main__":
    test_area_mass()
    test_crossed()
