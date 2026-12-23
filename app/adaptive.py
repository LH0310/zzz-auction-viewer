"""Hardware-aware admission control for local sampling, separate from the game."""

from dataclasses import dataclass
import os, json

MODES = ("balanced", "smooth", "quality", "custom")


def preferences(path):
    from decision.bid_preference import LABELS
    defaults=dict(bidPreference="return",alpha=90,paused=False,sound=True,sampling="balanced",maximum=60)
    try:
        src=json.loads(path.read_text(encoding='utf8'))
        for k,allowed in dict(bidPreference=LABELS,alpha=[75,90,100],paused=[True,False],sound=[True,False],sampling=MODES,maximum=range(1,61)).items():
            if type(src.get(k))==type(defaults[k]) and src[k] in allowed:defaults[k]=src[k]
    except (OSError,ValueError,KeyError,TypeError,AttributeError):pass
    return defaults


@dataclass(frozen=True)
class Device:
    logical: int
    physical: int
    efficient: int
    mask: int
    ram: int
    maximum: int

    @property
    def key(self):
        return (
            f"normal-{self.logical}-{self.physical}-{self.efficient}-{self.ram}-{self.mask:x}"
        )


def describe(rows, allowed, logical, ram, free):
    # Unknown topology or multiple CPU groups: avoid imposing affinity.
    cores = {}
    # A parked CPU still belongs to the process. Parking changes while the
    # machine idles. Sampling this flag at launch would pin the pool size,
    # affinity and learned device identity to one transient power state.
    live = [
        (i, k, c)
        for i, k, c, _parked in rows
        if 0 <= i < 64 and allowed & (1 << i)
    ]
    if not live or len(set(i for i, _, _ in live)) != len(live) or logical > 64:
        physical = max(1, min(logical, allowed.bit_count() or logical) // 2)
        slow = mask = 0
    else:
        for i, k, c in sorted(live):
            cores.setdefault(k, (i, c))
        physical = len(cores)
        low = min(c for i, c in cores.values())
        hybrid = any(c > low for i, c in cores.values())
        mask = sum(1 << i for i, c in cores.values() if hybrid and c == low)
        slow = mask.bit_count()
    # Limit concurrent jobs for UI and RAM headroom, independent of CPU class.
    usable = max(1, physical - max(1, (physical + 3) // 4))
    maximum = max(1, min(usable, (free - 1536) // 384, 60))
    return Device(logical, physical, slow, mask, ram, maximum)


def memory():
    import ctypes as c

    buf = (c.c_uint64 * 8)()
    buf[0] = 64
    if c.windll.kernel32.GlobalMemoryStatusEx(buf):
        return buf[1] >> 30, buf[2] >> 20
    return 0, 2304


def detect():
    import ctypes as c

    logical = os.cpu_count() or 1
    try:
        from perf_log import topology

        process, system = c.c_size_t(), c.c_size_t()
        if not c.windll.kernel32.GetProcessAffinityMask(
            c.c_void_p(-1), c.byref(process), c.byref(system)
        ):
            raise OSError
        return describe(topology(), process.value, logical, *memory())
    except (AttributeError, OSError, ValueError, IndexError):
        return describe([], 0, logical, 0, 2304)


def cpu_times():
    import ctypes as c

    idle, kernel, user = (c.c_uint64() for _ in range(3))
    if c.windll.kernel32.GetSystemTimes(c.byref(idle), c.byref(kernel), c.byref(user)):
        return idle.value, kernel.value + user.value


class Adaptive:
    def __init__(self, device, path=None):
        self.device = device
        self.path = path
        self.saved = {}
        self.votes = {}
        self.policy = ("balanced", device.maximum)
        self.key = None
        self.phase = "base"
        self.current = 0
        self.memory_limit = device.maximum
        self.next_read = 0
        self.previous = None
        self.saturated = False
        self.last_vote = {}
        self.device_id = device.key + "-" + os.getenv("PROCESSOR_IDENTIFIER", "")
        if path:
            try:
                data = json.loads(path.read_text(encoding="utf8"))
                if data["device"] == self.device_id:
                    self.saved = {
                        k: v
                        for k, v in data["limits"].items()
                        if type(v) == int and 1 <= v <= device.maximum
                    }
            except (ValueError, TypeError, OSError, AttributeError, KeyError):
                pass

    def set_policy(self, mode, limit):
        if mode in MODES and type(limit) == int:
            self.policy = (mode, max(1, min(limit, self.device.maximum)))

    def remember(self, name, n):
        # Require independent evidence windows before changing a device default.
        k = (name, n)
        if self.last_vote.get(name) == self.key[0]:
            return
        self.last_vote[name] = self.key[0]
        if self.saved.get(name) == n:
            return
        self.votes[k] = self.votes.get(k, 0) + 1
        if self.votes[k] < 2:
            return
        self.saved[name] = n
        self.votes.clear()
        if self.path:
            try:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(dict(device=self.device_id, limits=self.saved)),
                    encoding="utf8",
                )
                tmp.replace(self.path)
            except OSError:
                pass

    def budget(self, generation, bid, route, done, gain, now, cap, hot):
        mode, manual = self.policy
        if os.name == "nt" and now >= self.next_read:
            self.next_read = now + 2
            reading = cpu_times()
            if reading and self.previous:
                total = reading[1] - self.previous[1]
                self.saturated = (
                    total > 0 and (reading[0] - self.previous[0]) / total < 0.05
                )
            self.previous = reading
            free = memory()[1]
            if free < 1024:
                self.memory_limit = 1
            elif free < 2048:
                self.memory_limit = max(1, self.memory_limit // 2)
            elif free >= 3072:
                self.memory_limit = min(self.device.maximum, self.memory_limit + 2)
        upper = self.device.maximum
        if mode == "custom":
            upper = min(upper, manual)
        if mode == "smooth":
            upper = max(1, (upper + 1) // 2)
        if bid:
            upper = max(1, (upper + 1) // 2)
        name = f"{mode}-{manual if mode == 'custom' else 0}-{int(bid)}"
        step = max(1, upper // 6)
        start = max(1, upper - step)
        if mode == "quality" and not bid:
            start = upper
        elif bid:
            start = max(1, upper * 2 // 3)
        key = (generation, bid, route, name)
        cap = max(1, min(cap, upper, self.memory_limit))
        if hot or cap < upper:
            self.key = None
            self.phase = "cool"
            self.current = min(cap, max(1, upper // 2)) if hot else cap
            return self.current
        if key != self.key or route is None:
            self.key = key
            self.phase = "measure"
            self.current = min(upper, self.saved.get(name, start))
            self.at, self.count, self.gain = now, done, gain
        span = now - self.at
        if upper > 1 and span >= 5 and (done == self.count or gain <= self.gain):
            self.current = max(1, self.current - step)
            self.phase = "measure"
            self.at, self.count, self.gain = now, done, gain
        elif upper > 1 and span >= 2.5 and done - self.count >= 4 and gain > self.gain:
            rate = (gain - self.gain) / span
            self.at, self.count, self.gain = now, done, gain
            if self.phase == "measure":
                self.base, self.rate = self.current, rate
                self.current = (
                    min(upper, self.current + step)
                    if self.current < upper
                    else max(1, upper - step)
                )
                self.phase = "probe"
            elif self.phase == "probe":
                # Prefer the smaller pool unless the extra cores pay for themselves.
                threshold = {"quality": 1.02, "smooth": 1.12}.get(mode, 1.05)
                if self.saturated:
                    threshold = max(threshold, 1.1)
                high, low = max(self.base, self.current), min(self.base, self.current)
                fast, slow = (
                    (rate, self.rate) if self.current == high else (self.rate, rate)
                )
                self.current = high if fast >= slow * threshold else low
                self.rate = max(fast, slow)
                self.phase = "steady"
                self.remember(name, self.current)
            elif rate < (0.9 if self.saturated else 0.7) * self.rate:
                self.current = max(1, self.current - step)
                self.phase = "measure"
        return self.current
