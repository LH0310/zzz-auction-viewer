"""Windows sampler-only policy. Never change the viewer or the game's affinity."""

import os

NORMAL = 0x20


def masks(rows, allowed):
    """One sibling per fast core, reserving at least half of those cores."""
    levels = sorted({row[2] for row in rows})
    if len(levels) != 2 or len({r[0] for r in rows}) != len(rows):
        return None
    fast, slow = {}, {}
    for lp, core, level in sorted(rows):
        if not (0 <= lp < 64 and allowed & (1 << lp)):
            continue
        (fast if level == levels[-1] else slow).setdefault(core, lp)
    # Only enable the measured layout. Unknown configurations retain v90.
    if (
        len(rows) != 28
        or len(fast) != 8
        or len(slow) != 12
        or fast.keys() & slow.keys()
    ):
        return None
    return (
        sum(1 << v for v in sorted(fast.values())[-4:]),
        sum(1 << v for v in sorted(slow.values())[:12]),
    )


def topology():
    if os.name != "nt":
        return None
    import ctypes as c

    try:
        k = c.windll.kernel32
        if k.GetActiveProcessorGroupCount() != 1 or c.sizeof(c.c_void_p) != 8:
            return None
        allowed, system = c.c_size_t(), c.c_size_t()
        if not k.GetProcessAffinityMask(
            c.c_void_p(-1), c.byref(allowed), c.byref(system)
        ):
            return None
        size = c.c_ulong()
        fn = k.GetSystemCpuSetInformation
        fn(None, 0, c.byref(size), None, 0)
        if not 20 <= size.value <= 1048576:
            return None
        buf = c.create_string_buffer(size.value)
        if not fn(buf, size, c.byref(size), None, 0):
            return None
        raw = buf.raw
        rows = []
        pos = 0
        while pos < size.value:
            stride = int.from_bytes(raw[pos : pos + 4], "little")
            if stride < 20 or pos + stride > len(raw):
                return None
            if not any(raw[pos + 4 : pos + 8]) and not any(raw[pos + 12 : pos + 14]):
                if not raw[pos + 19] & 2:  # skip allocated CPU sets
                    rows.append((raw[pos + 14], raw[pos + 15], raw[pos + 18]))
            pos += stride
        pair = masks(rows, allowed.value)
        return (*pair, allowed.value) if pair else None
    except (OSError, AttributeError, ValueError):
        return None


def normal_priority():
    """Keep Windows in charge of CPU placement, including on hybrid CPUs."""
    if os.name != "nt":
        return True
    import ctypes as c

    return bool(c.windll.kernel32.SetPriorityClass(c.c_void_p(-1), NORMAL))


def configure(mode, mask=0):
    # Compatibility for old replay scripts. Never pin or lower a worker.
    return normal_priority()


def available():
    import ctypes as c

    if os.name != "nt":
        return False
    try:
        memory = (c.c_uint64 * 8)()
        memory[0] = 64
        return bool(
            c.windll.kernel32.GlobalMemoryStatusEx(memory) and memory[2] >= 6 * 1024**3
        )
    except (OSError, AttributeError):
        return False


class Capacity:
    """Probe one extra step per evidence window. Use only active-route completions."""

    def __init__(self, efficient=False):
        self.efficient = efficient
        self.key = None
        self.cool_until = 0.0
        self.limit = 8
        self.phase = "base"
        self.rate = None

    def budget(self, generation, bid, selected, done, now, cap, hot):
        floor, start, high = (4, 6, 8) if bid else (8, 12, 16)
        if self.efficient:
            start, high = (4, 6) if bid else (10, 12)
        key = (generation, bid, selected)
        if hot or cap < floor:
            self.cool_until = now + 3.0
        if now < self.cool_until:
            self.key = None
            self.phase = "cool"
            self.rate = None
            return min(floor, cap)
        if key != self.key:
            self.key = key
            self.limit = start
            self.phase = "measure"
            self.rate = None
            self.at, self.count = now, done
        if self.limit > cap or selected is None:
            self.at, self.count = now, done
            return min(self.limit, cap)
        span = now - self.at
        delta = done - self.count
        if span >= 2.5 and (delta >= 8 or span >= 5):
            rate = delta / span
            self.at, self.count = now, done
            if self.phase == "measure" and rate > 0:
                self.rate = rate
                self.limit = high
                self.phase = "probe"
            elif self.phase == "probe":
                if rate < self.rate * 1.05:
                    self.limit = start
                self.rate = rate
                self.phase = "steady"
            elif self.phase == "steady":
                if self.limit == high and rate < self.rate * 0.70:
                    self.limit = start
                    self.phase = "measure"
                self.rate = rate
        return min(cap, self.limit)
