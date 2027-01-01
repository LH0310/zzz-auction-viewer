"""Venue-specific calibration and large subtotal regressions."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from game_rules import NEWCOMER_RULES, WEALTHY
from valuation import pressure
from valuation.bank import Bank
from valuation.constraints import Scope
from valuation.group_search import PRICE, residual


def test_binding():
    for rules in (WEALTHY, NEWCOMER_RULES):
        reader = SimpleNamespace(bank=Bank(room=rules.name))
        pressure.bind_default(reader, "20261222-000000-00000000")
        assert reader.bank.pressure["room"] == rules.name
        if rules == WEALTHY:
            assert reader.position_model is None
        else:
            assert reader.position_model.room == rules.name


def test_subtotal():
    # One mandatory slot per item. Keep the price lattice at 50 coins.
    pool = np.flatnonzero(PRICE > 0)
    high = int(PRICE.argmax())
    n = 60000 // int(PRICE[high]) + 1
    total = n * int(PRICE[high]) * 50
    fixed = [np.array([high])] * n
    rate = np.ones(len(PRICE))
    zero = np.zeros(1, dtype=int)
    for scope in (Scope(3, 1, total=total), Scope(5, 1, mean=total / n)):
        mass = residual(scope, fixed, pool, rate, zero, zero, None, 0)
        assert mass is not None and mass[0] > 0


if __name__ == "__main__":
    test_binding()
    test_subtotal()
