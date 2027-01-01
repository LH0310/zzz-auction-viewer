"""One optional CUDA process for empirical weights, independent of recognition."""

import os
import time
from . import gpu_board
from functools import lru_cache
import numpy as np
from game_rules import WEALTHY

HISTORY = 4096
DRAWS = 32768
CAP = 40 * WEALTHY.increment // 50
_client = None
gpu_calls = 0


@lru_cache(1)
def table():
    return np.exp(-0.5 * ((np.arange(CAP + 1) * 50) / WEALTHY.increment) ** 2)


def units(a):
    if (
        a.ndim != 1
        or a.dtype.kind not in "iu"
        or not len(a)
        or a.min() < 0
        or a.max() >= 2**31
        or np.any(a % 50)
    ):
        return None
    return (a // 50).astype(np.int32)


def factors(prior, vals):
    h, v = units(prior.v), units(vals)
    if h is None or v is None:
        return (
            np.concatenate(
                [
                    prior.scale @ prior.kernel(prior.v, vals[i : i + 512])
                    for i in range(0, len(vals), 512)
                ]
            )
            if len(vals)
            else np.empty(0)
        )
    if _client and len(h) <= HISTORY and 256 <= len(v) <= DRAWS:
        result = _client.query(h, prior.scale, v)
        if result is not None:
            global gpu_calls
            gpu_calls += 1
            return result
    lut = table()
    return np.concatenate(
        [
            prior.scale
            @ lut[np.minimum(np.abs(h[:, None] - v[None, i : i + 512]), CAP)]
            for i in range(0, len(v), 512)
        ]
    )


def arrays(buf):
    a = np.frombuffer(buf, dtype=np.float64)
    return (
        a[:HISTORY].view(np.int32)[:HISTORY],
        a[HISTORY : 2 * HISTORY],
        a[2 * HISTORY : 2 * HISTORY + DRAWS].view(np.int32)[:DRAWS],
        a[-DRAWS:],
    )


class Client:
    def __init__(self, port, buf, state, pause, boards=None):
        self.port, self.state, self.pause = port, state, pause
        self.h, self.scale, self.v, self.y = arrays(buf)
        self.pending = False

        self.boards = gpu_board.views(boards) if boards is not None else None

    def summarize(self, ids):
        if (self.boards is None or self.state.value not in (1, 2)
                or time.monotonic() < self.pause.value or ids.ndim != 2
                or ids.dtype.kind not in "ui" or not 0 < ids.shape[1] <= 120
                or not 65536 <= ids.size <= gpu_board.CELLS or len(ids) > gpu_board.ROWS
                or ids.min() < 0 or ids.max() >= len(gpu_board.items)):
            return None
        try:
            if self.pending:
                if not self.port.poll():
                    return None
                self.port.recv_bytes()
                self.pending = False
            x, y = self.boards
            x[:ids.size].reshape(ids.shape)[:] = ids
            self.port.send((-len(ids), ids.shape[1]))
            self.pending = True
            if not self.port.poll(.005):
                self.pause.value = time.monotonic() + .1
                return None
            reply = self.port.recv_bytes()
            self.pending = False
            if reply == b"B":
                return y[:len(ids)].astype(np.int64).T
        except (OSError, EOFError, ValueError):
            self.state.value = -1
        return None

    def query(self, h, scale, v):
        if self.state.value not in (1, 2) or time.monotonic() < self.pause.value:
            return
        # Only one outstanding request may own this slot. Discard late replies.
        try:
            if self.pending:
                if not self.port.poll():
                    return
                self.port.recv_bytes()
                self.pending = False
            self.h[: len(h)] = h
            self.scale[: len(h)] = scale
            self.v[: len(v)] = v
            self.port.send((len(h), len(v)))
            self.pending = True
            if not self.port.poll(0.030):
                self.pause.value = time.monotonic() + 2
                return
            reply = self.port.recv_bytes()
            self.pending = False
            if reply == b"1":
                out = self.y[: len(v)].copy()
                if np.isfinite(out).all() and (out >= 0).all():
                    return out
        except (OSError, EOFError, ValueError):
            self.state.value = -1


def connect(shared):
    global _client
    _client = None
    if not shared:
        return
    slots, index, state, pause = shared
    with index.get_lock():
        k = index.value
        index.value += 1
    if k < len(slots):
        _client = Client(*slots[k][:2], state, pause, *slots[k][2:])


def load(g, boards=False):
    import ctypes as ct
    import hashlib
    from pathlib import Path

    code = (Path(__file__).resolve().parents[1] / "models/weight.ptx").read_bytes()
    if (
        hashlib.sha256(code).hexdigest()
        != "f8a3f484d8adc924fea61610c1b0f1b61377a534dbdacf84d2da67034ab0f864"
    ):
        raise ValueError("weight PTX")
    if boards:
        code = code.rstrip(b"\0") + gpu_board.source()
    g.call("cuModuleLoadData", ct.byref(g.module), ct.c_char_p(code))
    kernel = g.function(b"weight")
    lut = g.allocate(table().nbytes)
    g.upload(lut, table())
    h, s, v, y = [
        g.allocate(n) for n in (4 * HISTORY, 8 * HISTORY, 4 * DRAWS, 8 * DRAWS)
    ]

    def run(a, b, c, d):
        g.upload(h, a)
        g.upload(s, b)
        g.upload(v, c)
        u = ct.c_uint
        g.execute(
            kernel,
            (len(c) + 127) // 128,
            (h, s, v, lut, u(len(a)), u(len(c)), u(CAP), y),
            d,
        )

    a = np.array([1, 11, 100000, 300000], np.int32)
    b = np.array([0.1, 0.4, 0.2, 0.3])
    d = np.empty(4)
    run(a, b, a, d)
    expected = b @ np.exp(-0.5 * ((a[:, None] - a) * 50 / WEALTHY.increment) ** 2)
    if not np.allclose(d, expected, rtol=1e-12, atol=0):
        raise ValueError("weight parity")
    return run


def driver_present():
    # Neither AMD nor Intel systems should have to start a helper process to
    # discover that it cannot run. Do not load driver DLLs into the parent.
    import os
    from pathlib import Path
    root = os.getenv("SystemRoot")
    return bool(root) and all(
        (Path(root) / "System32" / name).is_file() for name in ("nvcuda.dll", "nvml.dll")
    )


def available_gpu(info):
    return (
        "used" in info
        and info.get("total", 0) - info.get("used", 0) >= 768
        and info.get("usage", 100) < 90
        and not info.get("thermal")
    )


def serve(slots, state, pause, stop):
    from multiprocessing.connection import wait
    from perf_log import Nvidia
    from contour_cuda import CudaGrid

    g = None
    try:
        nv = Nvidia()
        while True:
            info = nv.read()
            if available_gpu(info):
                break
            # Utilization is unavailable on some drivers. Do not poll an
            # unsupported device forever or claim the GPU is simply busy.
            if not {"total", "used", "usage"}.issubset(info):
                state.value = -1
                return
            state.value = 3
            if stop.wait(2):
                return
        g = CudaGrid.__new__(CudaGrid)
        g.open_device()
        with g.bound():
            enabled = bool(slots and len(slots[0]) == 3)
            run = load(g, enabled)
            ports = {slot[0]: arrays(slot[1]) for slot in slots}
            if enabled:
                board_run = gpu_board.load(g)
                boards = {p: gpu_board.views(buf) for p, _, buf in slots}
            state.value = 1
            check = 0
            used = False
            while ports and not stop.is_set():
                now = time.monotonic()
                if now >= check:
                    check = now + 1
                    state.value = (2 if used else 1) if available_gpu(nv.read()) else 3
                for p in wait(ports, timeout=0.1):
                    try:
                        m, n = p.recv()
                        if enabled and m < 0:
                            rows = -m
                            if (state.value == 3 or time.monotonic() < pause.value
                                    or rows > gpu_board.ROWS or not 0 < n <= 120
                                    or rows * n > gpu_board.CELLS):
                                p.send_bytes(b"0")
                                continue
                            x, y = boards[p]
                            board_run(x[:rows*n].reshape(rows, n), y[:rows])
                            used = True
                            state.value = 2
                            p.send_bytes(b"B")
                            continue
                        if (
                            state.value == 3
                            or time.monotonic() < pause.value
                            or not (0 < m <= HISTORY and 0 < n <= DRAWS)
                        ):
                            p.send_bytes(b"0")
                            continue
                        a, b, c, d = ports[p]
                        run(a[:m], b[:m], c[:n], d[:n])
                        used = True
                        state.value = 2
                        p.send_bytes(b"1")
                    except (EOFError, BrokenPipeError):
                        ports.pop(p, None)
    except Exception:
        state.value = -1
    finally:
        if g is not None and getattr(g, "ctx", None):
            g.close()


class Service:
    def __init__(self, ctx, count):
        self.state = ctx.RawValue("i", 0)
        self.pause = ctx.RawValue("d", 0)
        self.stop = ctx.Event()
        clients = []
        servers = []
        for _ in range(count):
            a, b = ctx.Pipe()
            buf = ctx.RawArray("d", 2 * (HISTORY + DRAWS))
            extra = ()
            if os.getenv("AUCTION_BOARD_GPU") == "1":
                extra = (ctx.RawArray("H", gpu_board.SIZE),)
            clients.append((a, buf, *extra))
            servers.append((b, buf, *extra))
        self.shared = (clients, ctx.Value("i", 0), self.state, self.pause)
        self.proc = ctx.Process(
            target=serve, args=(servers, self.state, self.pause, self.stop), daemon=True
        )
        self.proc.start()
        for p, *_ in servers:
            p.close()

    def status(self):
        if not self.proc.is_alive():
            return "cpu"
        if self.pause.value > time.monotonic():
            return "busy"
        return {0: "checking", 1: "ready", 2: "cuda", 3: "busy"}.get(
            self.state.value, "cpu"
        )

    def close(self):
        self.stop.set()
        self.proc.join(1)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(1)
        for p, *_ in self.shared[0]:
            p.close()
