"""Numerical equivalence checks for the sampling and quotation hot paths."""

from random import Random
from types import SimpleNamespace

import numpy as np
from decision.clue_value import payoff
from decision.random_clues import joint_categories
from decision.venue_market import WealthyMarket
from game_rules import CARDS, ITEMS, WEALTHY
from valuation.bank import Bank
from valuation.spatial import W, choose_bit, positions, starts


def test_position_masks_and_draw_sequence():
    rng = Random(123)
    for _ in range(100):
        free = rng.getrandbits(120)
        for w in range(1, 6):
            for h in range(1, 6):
                allowed = starts(w, h)
                for y in range(h):
                    for x in range(w):
                        allowed &= free >> (y * W + x)
                assert positions(free, w, h) == allowed
        reference = Random()
        reference.setstate(rng.getstate())
        occupied = [i for i in range(120) if free & (1 << i)]
        assert choose_bit(free, rng) == reference.choice(occupied)
        assert rng.getstate() == reference.getstate()


def test_numeric_clues_match_item_matrices():
    ids = np.random.default_rng(44).integers(len(ITEMS), size=(128, 23))
    ids[:, -1] = len(ITEMS)
    bank = Bank(ids, room=WEALTHY.name)
    for key, card in CARDS.items():
        if card["f"] != 8:
            continue
        op, axis, arg = (card["args"] + [0, 0])[:3]
        if axis in (6, 7):
            continue
        mask = {1: bank.v > 0, 2: bank.q == arg, 3: bank.c == arg, 5: bank.a == arg}[
            axis
        ]
        value = (bank.v * mask).sum(1)
        count = mask.sum(1)
        expected = {
            1: count,
            2: value,
            3: (bank.a * mask).sum(1),
            5: value / np.maximum(1, count),
            6: bank.q.max(1),
            7: bank.total / bank.area,
        }[op]
        np.testing.assert_array_equal(bank.signal(key), expected)


def test_payoff_interpolation_matches_small_batches():
    market = WealthyMarket([])
    v = np.r_[0.0, 50000.0, 100000000.0, np.random.default_rng(6).uniform(0, 2e7, 501)]
    w = np.full(len(v), 1.0 / len(v))

    def simulate(s):
        return payoff({"opponents": market, "w": w[s], "v": v[s]}, 3)

    np.testing.assert_allclose(
        simulate(slice(None)),
        np.hstack([simulate(slice(0, 252)), simulate(slice(252, None))]),
        rtol=1e-13, atol=1e-10,
    )


def test_hand_cache_reprices_and_rechecks_future():
    rng = np.random.default_rng(101)
    n = 96
    post = {
        "w": np.full(n, 1 / n),
        "v": rng.integers(4500000, 9000000, n),
        "source": SimpleNamespace(c=rng.integers(1, 7, (n, 6))),
        "ess": n,
        "_ceiling_payoffs": {1: True},
        "_paired": True,
    }
    live = np.ones((n, 6), dtype=bool)
    pos = np.zeros((n, 6), dtype=int)
    folds = np.arange(n) // 12 % 4
    shared = {}
    for count in (1, 1, 3):
        future = np.arange(n) % count
        utility = rng.normal(size=(25, n))
        args = post, live, pos, 2, future, utility, folds
        assert joint_categories(*args, prepared=shared) == joint_categories(
            *args, prepared={}
        )
