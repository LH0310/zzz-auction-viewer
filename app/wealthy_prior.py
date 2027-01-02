"""Frozen wealthy-room statistics. Never load a match log from the package."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from game_rules import CURRENT_FROM, ITEMS, WEALTHY

PATH = Path(__file__).resolve().parents[1] / "trained" / "wealthy.npz"


@lru_cache(1)
def read():
    manifest = PATH.parent.parent / "trained.sha256"
    digest = next(line.split()[0] for line in manifest.read_text().splitlines()
                  if line.endswith("  trained/wealthy.npz"))
    if sha256(PATH.read_bytes()).hexdigest() != digest:
        raise ValueError("富豪场预训练校验失败")
    with np.load(PATH, allow_pickle=False) as f:
        d = dict(f)
    if (str(d["economy"]) != CURRENT_FROM or
            not np.array_equal(d["catalogue"], np.asarray(ITEMS, str))):
        raise ValueError("富豪场预训练版本不匹配")
    d["screened"] = frozenset(d["screened"].tolist())
    for k in ("profiles", "prices", "hybrid"):
        d[k] = tuple(map(tuple, d[k].tolist()))
    return d


def before(key):
    if not key or len(key) < 15 or key[8] != "-":
        return None
    try:
        d = read()
    except (OSError, ValueError, KeyError, BadZipFile, EOFError, StopIteration):
        return None
    return d if key[:15] > str(d["end"]) else None


def included(d, key):
    return d is not None and sha256(key.encode()).hexdigest()[:32] in d["screened"]


def edge(d, rows, gross):
    """Update the fitted logit with local observations using its frozen curvature."""
    from decision.auction_edge import features
    from decision.opponents import logistic

    base, games, maximum = d["beta"], int(d["games"]), int(d["maximum"])
    events = [(k, b) for k, b in rows if k in gross and not included(d, k)]
    if not events:
        return base, games, maximum
    counts = Counter((k, b["own"]) for k, b in events)
    price, value, stage, own, target, weight = np.array([
        (b["price"], gross[k], b["stage"], b["own"], b["reply"], 1 / counts[k, b["own"]])
        for k, b in events
    ]).T
    x = features(price, value, stage, own)
    beta = base.copy()
    for _ in range(12):
        p = logistic(x @ beta)
        step = np.linalg.solve(
            d["info"] + x.T @ ((weight * p * (1 - p))[:, None] * x),
            x.T @ (weight * (target - p)) - d["info"] @ (beta - base),
        )
        beta += step
        if np.max(abs(step)) < 1e-7:
            break
    return beta, games + len({k for k, _ in events}), max(maximum, int(price.max()))


def apply(d, reader):
    import os
    from item_prior import reference
    from valuation.pressure import bind

    b = reader.bank
    assert b.room == WEALTHY.name
    bind(b, dict(room=b.room, n=int(d["n"]), log=d["log"], sku=d["sku"]))
    # Local item ratios already include shrinkage. Pool by inventory count.
    n, partial = b.prior_sample
    count = len(d["profiles"])
    a = n / (count + n)
    b.item_log_ratio = (1 - a) * d["ratio"] + a * b.item_log_ratio
    b.set_proxies(reference(b.room)[0] * np.exp(b.item_log_ratio[:-1]))
    b.prior_sample = (count + n, partial)
    b.layout.local_counts = d["profiles"] + b.layout.local_counts
    b.layout.s_counts = tuple(row[3] for row in d["profiles"]) + b.layout.s_counts
    reader.room_values = (d["prices"] + reader.room_values)[-128:]
    b.tail_history = tuple(map(int, d["tail"] + b.tail_history))
    if os.getenv("AUCTION_BOX_LAW", "on") == "on":
        local = getattr(b, "box_law", None)
        count = int(d["boxes"])
        total = count + (local["n"] if local else 0)
        model = dict(room=b.room, n=total)
        for k in ("table", "bias"):
            value = d[k] if not local else d[k] + (np.asarray(local[k]) - d[k]) * (1 - count / total)
            model[k] = value.tolist()
        b.box_training = b.box_law = model
