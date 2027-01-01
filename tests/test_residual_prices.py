"""Replay visible clues only. --full compares each of the four board changes."""

import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from game_rules import WEALTHY
from valuation import kernels
from valuation.bank import Bank
from valuation.constraints import Scope
from valuation.service import Evidence, supported


def scenarios():
    tiles = [
        dict(x=3, y=2, q="C", w=2, h=2),
        dict(x=7, y=5, q="C", w=3, h=3),
        dict(x=2, y=4, q="S", w=3, h=4, c="收藏纪念"),
        dict(x=7, y=2, q="B", w=1, h=2, c="音像文件"),
        dict(x=6, y=4, q="B", w=2, h=1, c="珠宝饰品"),
        dict(x=11, y=7, w=1, h=2, c="收藏纪念"),
        dict(x=4, y=8, w=2, h=1, c="工业物资"),
        dict(x=3, y=9, w=1, h=1, c="收藏纪念"),
        dict(x=3, y=0, q="B", w=2, h=2),
        dict(x=8, y=0, q="B", w=3, h=3),
        dict(x=10, y=8, q="B", w=1, h=1),
    ]
    for size in (2, 3, 8, 11):
        # The two B colours appeared only in round two.
        board = [dict(t) for t in tiles[:size]]
        if size == 8:
            for t in board[3:5]:
                del t["q"]
        yield Evidence.capture(
            "CB" if size == 11 else "C",
            board,
            {8510: 285555.56},
            (0, 0.0),
            confirmed=size == 11,
        )


def native():
    return kernels.enabled() and hasattr(kernels.lib, "residual_prices")


def compare(e, n, seed):
    # Disable just this kernel, keeping identical proposals and placement.
    bank = Bank(room=WEALTHY.name)

    def solve():
        return e.estimate(bank, (), None, n, seed=seed, recover=False)

    start = perf_counter()
    with patch.object(kernels, "Residual", side_effect=kernels.ResidualFallback):
        expected = solve()
    elapsed = perf_counter() - start
    if native():
        calls = []
        original = kernels.Residual.run

        def checked(engine, root, data):
            try:
                original(engine, root, data)
            except kernels.ResidualFallback as exc:
                raise AssertionError("unexpected reference retry") from exc
            calls.append(len(data))

        start = perf_counter()
        with patch.object(kernels.Residual, "run", checked):
            actual = solve()
        fast = perf_counter() - start
        assert calls
        assert supported(actual) == supported(expected)
        for field in ("ess", "solver", "layouts", "catalogueChecked"):
            assert actual.get(field) == expected.get(field)
        for field in ("v", "w", "q"):
            np.testing.assert_array_equal(actual[field], expected[field])
        np.testing.assert_array_equal(actual["source"].ids, expected["source"].ids)
        print(
            len(e.tiles),
            n,
            seed,
            "reference/native seconds",
            round(elapsed, 3),
            round(fast, 3),
        )
    if len(e.tiles) == 2 and n == 224:
        assert supported(expected)
    if supported(expected):
        src = expected["source"]
        assert np.all(
            np.abs(src.signal(8510)[expected["w"] > 0] - 285555.56) <= 0.00501
        )


def test_opening_mean():
    assert Scope(3, 2, mean=285555.56).goal(9) == 51400
    compare(next(scenarios()), 224, 259831)


def test_word_boundaries():
    if not native():
        return
    # Multiple catalogue prices, including exact 64-bit shifts, zero
    # non-membership and an impossible count/price pair.
    pool = (0, 1, 2, 3)
    opts = tuple((d, 0.25, (j,), (0.25,)) for j, d in enumerate((0, 63, 64, 129)))
    spec = (pool, pool)
    goals = tuple((n, s) for n in range(3) for s in range(259))
    engine = kernels.Residual({(spec, goals): []}, {pool: (129, opts)}, 258, 0, 1500000)
    expected = np.zeros((3, 259))
    for a, *_ in opts:
        for b, *_ in opts:
            expected[int(a > 0) + int(b > 0), a + b] += 0.0625
    np.testing.assert_array_equal(engine.evaluate(spec, goals, False), expected.ravel())
    engine.head[4] = 100
    np.testing.assert_array_equal(engine.evaluate(spec, goals, True), expected.ravel())
    assert engine.head[7] == 2


def test_restart_after_draw():
    if not native():
        return
    from game_rules import CATS
    from valuation.constraints import draw, Slots
    from valuation.spatial import Layouts

    items = [("C", CATS[j], 1, 1, price) for j, price in ((0, 50), (0, 150), (1, 100))]
    layout = Layouts(
        items, profiles=[], freq=np.array([0.25, 0.25, 0.5]), occupancy=(5, 1)
    )
    ids = np.tile([0, 1, 2, 2], (192, 1))
    at = np.tile(np.arange(4), (192, 1))

    def sample():
        rng = np.random.default_rng(19)
        result = draw(
            Scope(3, 1, mean=100),
            Slots(layout, []),
            ids,
            at,
            np.zeros_like(ids, bool),
            np.ones(len(ids)),
            rng,
        )
        return (*result, rng.random(5))

    with patch.object(kernels, "Residual", side_effect=kernels.ResidualFallback):
        baseline = sample()
    original = kernels.Residual.sample
    calls = []

    def exhausted(engine, *args):
        original(engine, *args)
        calls.append(True)
        raise kernels.ResidualFallback

    with patch.object(kernels.Residual, "sample", exhausted):
        restarted = sample()
    assert calls
    for actual in (sample(), restarted):
        for expected, found in zip(baseline, actual):
            np.testing.assert_array_equal(expected, found)


if __name__ == "__main__":
    test_restart_after_draw()
    test_word_boundaries()
    if "--full" in sys.argv:
        assert native(), "native residual kernel required for full comparison"
        for e in scenarios():
            for n, seed in ((224, 259831), (896, 3000001), (896, 3007920)):
                compare(e, n, seed)
    else:
        test_opening_mean()
    print("PASS category mean fallback", "native parity" if native() else "reference")
