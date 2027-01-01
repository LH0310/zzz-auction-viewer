"""Run with AUCTION_BOARD_GPU=1 to require a working NVIDIA helper."""
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from game_rules import ITEMS
from valuation import accelerator as acc
from valuation.bank import Bank


def test_board_gpu():
    ids = np.random.default_rng(52).integers(len(ITEMS)+1, size=(4096, 48), dtype=np.uint16)
    ref = Bank(ids.copy())
    service = None
    try:
        if os.getenv("AUCTION_BOARD_GPU") == "1":
            service = acc.Service(mp.get_context("spawn"), 1)
            acc.connect(service.shared)
            for _ in range(100):
                if service.status() in ("ready", "cuda", "cpu"):
                    break
                time.sleep(.05)
            assert service.status() in ("ready", "cuda"), service.status()
        got = Bank(ids)
        assert hasattr(got, "_packed_ids") == bool(service)
        ids[:] = 0
        for name in ("total", "area", "qa", "n", "q", "c", "a", "v"):
            np.testing.assert_array_equal(getattr(got, name), getattr(ref, name))
        assert not hasattr(Bank(ids[:8]), "_packed_ids")
        print("PASS board summary", "CUDA" if service else "CPU")
    finally:
        acc.connect(None)
        if service:
            service.close()


if __name__ == "__main__":
    test_board_gpu()
