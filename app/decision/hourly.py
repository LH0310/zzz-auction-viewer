"""Value the time released by an earlier auction at a measured renewal rate."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from time import strptime

from game_rules import WEALTHY


@dataclass(frozen=True)
class Rate:
    coins_per_second: float
    extra23: float
    extra24: float
    extra34: float
    public: tuple | None = None
    lot: tuple | None = None

    def for_phase(self, phase):
        if phase == "buy":
            return self
        data = {"pub": self.public, "lot": self.lot}.get(phase)
        return Rate(self.coins_per_second, *data) if data is not None else None

    def delays(self, rd, reached_third, reached_fourth):
        """Seconds relative to ending now, on the same paths used for fee and revenue."""
        if rd == 3:
            return {"now": 0.0, "wait": reached_fourth * self.extra34}
        if rd != 2:
            raise ValueError("Expected an early auction round")
        return {
            "now": 0.0,
            "third": reached_third * self.extra23,
            "wait": (reached_third - reached_fourth) * self.extra23 + reached_fourth * self.extra24,
        }


def durations(values):
    times = tuple(values[k] for k in ("23", "24", "34"))
    if any(type(x) not in (int, float) or not 0 <= x <= 600 for x in times) or times[0] > times[1]:
        raise ValueError("Invalid phase durations")
    return times


def load(folder, match_id):
    """A profile is local, venue-specific and eligible only for games after its cutoff."""
    try:
        path = Path(folder) / "wealthy-hourly.json"
        if not path.is_file() or path.stat().st_size > 4096:
            return None
        d = json.loads(path.read_text(encoding="utf8"))
        if (
            type(d["schema"]) is not int
            or d["schema"] != 1
            or d["venue"] != WEALTHY.name
            or not re.fullmatch(r"[0-9]{8}-[0-9]{6}", d["through"])
            or not re.fullmatch(r"[0-9]{8}-[0-9]{6}", match_id[:15])
            or d["through"] >= match_id[:15]
        ):
            return None
        strptime(d["through"], "%Y%m%d-%H%M%S")
        strptime(match_id[:15], "%Y%m%d-%H%M%S")
        n, net, seconds = d["games"], d["net"], d["seconds"]
        delta = durations(d["buySeconds"])
        late = d.get("phaseSeconds", {})
        if not isinstance(late, dict):
            return None
        pub = durations(late["pub"]) if "pub" in late else None
        lot = durations(late["lot"]) if "lot" in late else None
        if (
            type(n) is not int
            or n < 1
            or type(net) is not int
            or net <= 0
            or type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            return None
        rate = net / seconds
        return Rate(rate, *delta, public=pub, lot=lot) if math.isfinite(rate * 3600) else None
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None


def choose(net, option, delay, rate, affordable):
    """Optimize E[profit - rate * duration]. The forgone card belongs only to rushing now."""
    if not {"now", "wait"} <= net.keys():
        raise ValueError("Expected both rush and wait")
    score = {k: v - rate * delay[k] - (option if k == "now" else 0) for k, v in net.items()}
    future = max((k for k in net if k != "now"), key=score.get)
    delta = net["now"] - net[future] - option
    saved = delay[future] - delay["now"]
    gain = delta + rate * saved
    return {
        "alternative": future,
        "choice": "now" if affordable and gain > 0 else future,
        "netDelta": round(delta),
        "secondsSaved": round(saved, 2),
        "timeValue": round(rate * saved),
        "scoreDelta": round(gain),
        "hourlyRate": round(rate * 3600),
        "extraSeconds": {k: round(delay[k], 2) for k in net},
    }
