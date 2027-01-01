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


def test_mean_spatial_exhaustion_uses_group_solver():
    from unittest.mock import patch
    import pytest
    from valuation.ordered import PartitionLimit, SearchExhausted

    bank = Bank(room=WEALTHY.name)
    tiles = [dict(x=0,y=0,w=1,h=1,q="S")]
    facts = {8515: 298571.43, 8516: 273750, 8201: 24, 8203: 2}
    with patch.object(bank, "_estimate", side_effect=[SearchExhausted(), dict(ess=12, layouts=8)]) as solve:
        assert bank.estimate(tiles, facts)["layoutApproximation"]
        assert solve.call_args.kwargs["groups"]
    with patch.object(bank, "_estimate", side_effect=[SearchExhausted("miss"), None]):
        with pytest.raises(SearchExhausted, match="miss"):
            bank.estimate(tiles, facts)
    with patch.object(bank, "_estimate", side_effect=PartitionLimit()) as solve:
        with pytest.raises(PartitionLimit):
            bank.estimate(tiles, facts)
        solve.assert_called_once()
