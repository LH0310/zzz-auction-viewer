"""After-close, isolated replay. No live estimator or bid policy consumes this file."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from game_rules import WEALTHY, current_match, recorded_venue, ITEMS
from journal import Journal, NAME, ROOT, locate, records
from learning_gate import assess
from stock import amount
from valuation.bank import Bank
from valuation.service import Evidence, supported
from viewer_version import VERSION

FOLDER = "joint-shadow-110"
ref = np.array(
    json.loads((Path(__file__).parent / "valuation" / "wealthy.json").read_bytes())[
        "jointRows"
    ]
)
ref = np.column_stack([ref[:, :5].sum(1), ref[:, 5], ref[:, 3], ref[:, 4]])


def features(x):
    u = ((x[:, :4] - ref.mean(0)) / ref.std(0)).clip(-3, 3)
    return np.column_stack(
        [u] + [u[:, i] * u[:, j] for i in range(4) for j in range(i, 4)]
    )


def update(x, truth):
    states, inv = np.unique(x[:, :4], axis=0, return_inverse=True)
    w = np.bincount(inv.ravel(), weights=x[:, 5] / x[:, 5].sum())
    f = features(states)
    mu = w @ f
    return dict(
        grad=(features(np.array([truth]))[0] - mu).tolist(),
        info=(((f - mu).T * w) @ (f - mu)).tolist(),
    )


def prior(folder, key):
    grad = np.zeros(14)
    info = np.diag([8.0] * 4 + [32.0] * 10)
    count = 0
    for f in sorted(folder.glob("*.json")):
        if not NAME.fullmatch(f.stem) or f.stem[:15] >= key[:15]:
            continue
        row = json.loads(f.read_bytes())
        if (
            row.get("id") != f.stem
            or row.get("venue") != WEALTHY.name
            or not current_match(row)
            or not row.get("update")
        ):
            continue
        grad += row["update"]["grad"]
        info += row["update"]["info"]
        count += 1
    return count, np.linalg.solve(info, grad)


def snapshot(path):
    s = m = last = None
    for a in records(path):
        if a.get("event") != "frame":
            continue
        s = a.get("state", s)
        m = a.get("model", m)
        if (
            s
            and s.get("phase") == "bid"
            and not s.get("issue")
            and not s.get("venueConflict")
            and s.get("venue") == WEALTHY.name
            and m
            and not m.get("partial")
            and m.get("q")
        ):
            last = (s, m, a["seq"])
    if last:
        s, m, seq = last
        return (
            Evidence.capture(
                s["closed"],
                s["tiles"],
                {int(k): v for k, v in s["facts"].items()},
                (0, 0.0),
                **Evidence.recorded(s),
            ),
            seq,
            m["q"],
        )


def solve(ctx, e, k):
    try:
        p = e.estimate(
            ctx.bank,
            ctx.room_values,
            ctx.opponents,
            448,
            seed=731841 + 7919 * k,
            recover=False,
        )
    except (ArithmeticError, ValueError):
        return
    if not supported(p) or not hasattr(p.get("source"), "ids") or p.get("cellPrice"):
        return
    src = p["source"]
    t = p["w"] > 0
    w = p["w"][t]
    return np.column_stack(
        [
            (src.a[t] > 0).sum(1),
            src.area[t],
            (src.q[t] == 4).sum(1),
            (src.q[t] == 5).sum(1),
            p["v"][t],
            w / w.sum(),
            np.flatnonzero(t) // 12,
        ]
    )


def adjust(x, beta):
    w = x[:, 5] * np.exp((features(x) @ beta).clip(-1.5, 1.5))
    w /= w.sum()
    mass = np.bincount(x[:, 6].astype(int), weights=w)
    if w @ w > 0.1 or mass @ mass > 0.2:
        return x[:, 5]
    return w


def summarize(x, w, y):
    w = w / w.sum()
    o = x[:, 4].argsort()
    v = x[o, 4]
    p = w[o]
    c = p.cumsum()
    mean = w @ x[:, :5]
    ans = dict(
        mean=mean.tolist(),
        z=np.bincount(x[:, 3].astype(int), weights=w).tolist(),
        q=v[np.searchsorted(c, [0.1, 0.5, 0.9])].tolist(),
    )
    if y:
        ans.update(
            error=float(mean[-1] - y),
            absolute=float(abs(mean[-1] - y)),
            crps=float(abs(v - y) @ p - (v * p) @ (2 * c - p - 1)),
        )
    return ans


def replay(folder, key):
    game = json.loads((folder / "rounds" / (key + ".json")).read_bytes())
    if (
        game.get("id") != key
        or not current_match(game)
        or recorded_venue(game) != WEALTHY.name
    ):
        return
    row = dict(id=key, venue=WEALTHY.name, version=VERSION)
    saved = snapshot(locate(folder, key))
    if not saved:
        return dict(row, status="no-bid")
    e, seq, q = saved
    count, beta = prior(folder / FOLDER, key)
    row.update(seq=seq, liveQ=q, training=count)
    contexts = []
    for active in (False, True):
        ctx = SimpleNamespace(bank=Bank(room=WEALTHY.name))
        ctx.bank.layout.count_strata = active
        j = Journal(folder)
        j.id = key
        j.bind(ctx, WEALTHY)
        contexts.append(ctx)
    pairs = []
    for k in range(4):
        a, b = [solve(ctx, e, k) for ctx in contexts]
        if a is not None and b is not None:
            pairs.append((a, b))
    if not pairs:
        return dict(row, status="no-pair")
    a, b = [np.vstack(x) for x in zip(*pairs)]
    weights = np.concatenate([adjust(pair[1], beta) for pair in pairs])
    y = amount(game) if game.get("valueEligible") else None
    row.update(
        status="paired",
        batches=len(pairs),
        truth=y,
        control=summarize(a, a[:, 5], y),
        joint=summarize(b, weights, y),
    )
    if y:
        slots, review = assess(game)
        if (
            review.get("status") == "accepted"
            and slots
            and all(len({ITEMS[i][1] for i in group}) == 1 for group in slots)
        ):
            items = game["stock"]["items"]
            obs = [
                len(items),
                sum(t["w"] * t["h"] for t in items),
                sum(t["q"] == "S" for t in items),
                sum(t["q"] == "Z" for t in items),
            ]
            row.update(actual=obs, update=update(b, obs))
    return row


def main(folder, key):
    if not NAME.fullmatch(key):
        raise ValueError(key)
    dest = folder / FOLDER
    dest.mkdir(exist_ok=True)
    target = dest / (key + ".json")
    if target.exists():
        return
    try:
        row = replay(folder, key)
    except Exception as err:
        row = dict(id=key, status="error", reason=type(err).__name__)
    if row:
        temp = target.with_suffix(".tmp")
        temp.write_text(
            json.dumps(row, allow_nan=False, ensure_ascii=False), encoding="utf8"
        )
        os.replace(temp, target)


if __name__ == "__main__":
    main(ROOT, sys.argv[1])
