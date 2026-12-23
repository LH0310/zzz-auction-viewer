"""Local device, load, saved settings and accelerator safety checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import multiprocessing as mp
from adaptive import describe, Adaptive
from valuation.accelerator import Client, available_gpu, factors, HISTORY, DRAWS
from valuation.empirical import Empirical
from desktop_core import preferences


def test_policy():
    hybrid = [(i, i // 2, 1, 0) for i in range(16)] + [
        (i, i - 8, 0, 0) for i in range(16, 28)
    ]
    d = describe(hybrid, (1 << 28) - 1, 28, 32, 14000)
    assert (d.physical, d.efficient, d.maximum) == (20, 12, 15)
    # At idle Windows parked eight of twelve E-cores on a 14700F. The
    # adaptive pool is created once, so its ceiling must still be fifteen.
    idle = [(i, k, c, int(i >= 20)) for i, k, c, _ in hybrid]
    assert describe(idle, (1 << 28) - 1, 28, 32, 14000) == d
    assert describe(idle, (1 << 20) - 1, 28, 32, 14000).maximum == 9
    for cores in (2, 4, 6, 8, 16):
        rows = [(i, i // 2, 0, 0) for i in range(cores * 2)]
        dev = describe(rows, (1 << (cores * 2)) - 1, cores * 2, 16, 8000)
        assert dev.physical == cores and dev.maximum < cores and dev.mask == 0
    assert describe([], 0, 4, 4, 1200).maximum == 1
    assert describe(hybrid, 0xFFFF, 28, 32, 14000).maximum == 6
    assert describe(hybrid, (1 << 28) - 1, 28, 32, 2000).maximum == 1
    from dataclasses import replace
    d = replace(d, maximum=12)  # exercise the original 12-worker feedback profile
    with TemporaryDirectory() as folder:
        path = Path(folder) / "sampling.json"
        a = Adaptive(d, path)
        a.next_read = float("inf")
        for epoch in [1, 2]:
            assert a.budget(epoch, False, 1, 0, 0, 0, 12, False) == 10
            assert a.budget(epoch, False, 1, 10, 500, 3, 12, False) == 12
            assert a.budget(epoch, False, 1, 25, 1100, 6, 12, False) == 12
        assert Adaptive(d, path).saved["balanced-0-0"] == 12
        assert not Adaptive(dev, path).saved
        a.set_policy("smooth", 12)
        assert a.budget(3, False, 1, 0, 0, 7, 12, False) <= 6
        a.set_policy("quality", 12)
        assert a.budget(4, False, 1, 0, 0, 8, 12, False) == 12
        assert a.budget(4, False, 1, 0, 0, 9, 12, True) <= 6
        a.set_policy("custom", 3)
        assert a.budget(5, False, 1, 0, 0, 10, 12, False) <= 3
        assert a.budget(5, True, 1, 0, 0, 11, 12, False) <= 2
        a.set_policy("balanced", 12)
        a.budget(6, False, 1, 0, 0, 12, 12, False)
        assert a.budget(6, False, 1, 10, 500, 15, 12, False) == 10
        assert a.budget(6, False, 1, 15, 990, 18, 12, False) == 10
        path.write_text('{"sampling":"custom","maximum":2}')
        assert preferences(path)["maximum"] == 2
        path.write_text('{"sampling":"oops","maximum":true}')
        assert (
            preferences(path)["sampling"] == "balanced"
            and preferences(path)["maximum"] == 60
        )


def test_weights():
    import os
    from unittest.mock import patch
    from valuation.accelerator import driver_present

    with TemporaryDirectory() as tmp, patch.dict(os.environ, SystemRoot=tmp):
        system = Path(tmp) / "System32"
        system.mkdir()
        assert not driver_present()
        (system / "nvcuda.dll").touch()
        assert not driver_present()
        (system / "nvml.dll").touch()
        assert driver_present()
    assert not available_gpu({"total": 3000, "usage": 50})

    info = dict(total=4000, used=500, usage=82)
    assert available_gpu(info) and not available_gpu(dict(info, usage=99))
    assert not available_gpu(dict(info, used=3900)) and not available_gpu({})
    scale = np.array([0.2, 0.3, 0.5])
    prior = Empirical([100, 500, 1500], scale)
    for offset in (0, 1):
        vals = np.arange(0, 25000000, 5000) + offset
        np.testing.assert_allclose(
            factors(prior, vals),
            scale @ prior.kernel(prior.v, vals),
            rtol=1e-12,
            atol=1e-15,
        )
    port, server = mp.Pipe()
    buf = mp.RawArray("d", 2 * (HISTORY + DRAWS))
    state = SimpleNamespace(value=1)
    pause = SimpleNamespace(value=0)
    c = Client(port, buf, state, pause)
    v = np.array([1, 2, 3], np.int32)
    assert c.query(v, scale, v) is None and c.pending
    assert server.recv() == (3, 3)
    server.send_bytes(b"1")
    pause.value = 0
    server.send_bytes(b"0")
    assert c.query(v, scale, v) is None and not c.pending
    port.close()
    server.close()


def test_placement():
    import os
    from random import Random
    from unittest.mock import patch
    from valuation import placement, group_search
    from valuation.spatial import free_mask, covers

    if os.name != "nt" and not placement.fn:
        return
    assert placement.fn and placement.kernels.enabled()
    gen = np.random.default_rng(42)
    for tiles in ([], [dict(x=2, y=2), dict(x=3, y=8)]):
        marks = {
            j: {wh: covers(t["x"], t["y"], *wh) for wh in set(group_search.SHAPES)}
            for j, t in enumerate(tiles)
        }
        for cols in (12, 25, 39):
            ids = gen.integers(0, len(group_search.SHAPES), size=(1000, cols))
            ids[:, -2:] = group_search.EMPTY
            a, b = Random(48), Random(48)
            with patch.object(placement, "fn", None):
                k, t = group_search.place(tiles, marks, free_mask(tiles), ids, a)
            l, u = group_search.place(tiles, marks, free_mask(tiles), ids, b)
            assert (
                np.array_equal(k, l)
                and np.array_equal(t, u)
                and a.getstate() == b.getstate()
            )


if __name__ == "__main__":
    test_placement()
    test_policy()
    test_weights()
    print("PASS adaptive devices, fallback, profiles, late replies and weights")
