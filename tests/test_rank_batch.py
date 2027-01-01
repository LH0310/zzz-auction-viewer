"""Compare both proposals with the same seed, including empty witness pools."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from game_rules import ITEMS, NEWCOMER_RULES
from valuation.bank import Bank
from valuation.constraints import rank_draw, _batch_rank


def test_rank_batch():
    layout = Bank(room=NEWCOMER_RULES.name).layout
    rng = np.random.default_rng(747)
    ids = np.repeat(rng.integers(len(ITEMS), size=(128, 16)), 12, 0)
    ids[:, -1] = len(ITEMS)
    at = np.broadcast_to(np.arange(16), ids.shape).copy()
    at[:, -1] = -1
    bank = Bank(ids)
    for seed in range(8):
        j = int(ids[12 * seed, bank.q[12 * seed].argmax()])
        for amount in [ITEMS[j][-1], -1]:
            tiles = [dict(x=1, y=0, c=ITEMS[j][1], itemId=j)] if seed % 2 else []
            a = rng.random(len(ids))
            b = a.copy()
            args = bank, layout, at, tiles
            with patch("valuation.constraints._batch_rank", return_value=None):
                old, mask, tied = rank_draw(*args, a, seed, 8401, amount)
            with patch("valuation.constraints._batch_rank", wraps=_batch_rank) as batch:
                new, other, ties = rank_draw(*args, b, seed, 8401, amount)
                assert batch.called
            for x, y in [(a,b), (old.ids,new.ids), (mask,other), (tied,ties)]:
                np.testing.assert_array_equal(x, y)
    print("PASS seeded rank proposal parity")


if __name__ == "__main__":
    test_rank_batch()
