"""Wealthy final auction. Conditional on an opportunity to take the next tick."""

from collections import Counter
import numpy as np
from game_rules import WEALTHY as W
from .opponents import logistic
from .final import ceiling


def features(price, value, stage, own):
    x, y, r, o = np.broadcast_arrays(
        (price - 6e6) / 1e6, (value - 6e6) / 1e6, stage, own
    )
    return np.stack([np.ones_like(x), x, y, o, x * o, y * o, r == 2, r == 3], -1)


def fit(rows, values):
    # One unit of evidence per game per leader type. Exclude censored replies.
    events = [
        (key, b) for key, b in rows if key in values and type(b.get("reply")) is bool
    ]
    counts = Counter((key, b["own"]) for key, b in events)
    if {b["reply"] for _, b in events if b["own"]} != {True, False}:
        return None
    price, truth, stage, own, y, weight = np.array(
        [
            (
                b["price"],
                values[k],
                b["stage"],
                b["own"],
                b["reply"],
                1 / counts[k, b["own"]],
            )
            for k, b in events
        ]
    ).T
    X = features(price, truth, stage, own)
    # Shared slopes with regularized adjustments for bids placed by us.
    beta = np.zeros(X.shape[1])
    penalty = np.diag([1, 2, 2, 2, 5, 5, 5, 5])
    for _ in range(12):
        p = logistic(X @ beta)
        step = np.linalg.solve(
            penalty + X.T @ ((weight * p * (1 - p))[:, None] * X),
            X.T @ (weight * (y - p)) - penalty @ beta,
        )
        beta += step
        if np.max(abs(step)) < 1e-7:
            break
    return beta, len(set(k for k, b in events)), int(price.max())


def hazard(model, price, value, stage, own):
    return logistic(features(price, value, stage, int(own)) @ model[0])


def posterior(hist):
    # A position decision carries the actual legal price support. Never
    # rebuild or shift bin centres for this path.
    if "_candidates" in hist:
        return hist["_candidates"]
    # Legacy non-position histograms, including the rush and jump signals.
    if "point" in hist:
        return np.array([float(hist["point"])]), np.ones(1)
    w = np.asarray(hist["mass"], float)
    if (
        w.ndim != 1
        or not len(w)
        or not np.isfinite(w).all()
        or w.min() < 0
        or w.sum() <= 0
    ):
        raise ValueError("invalid price histogram")
    w = w / w.sum()
    v = (np.arange(len(w)) + 0.5) * hist["step"] + hist["start"]
    return v + hist["mean"] - v @ w, w


def candidate_moments(model, grid, n, v, w, stage):
    """Integrate every legal draw, keeping just one continuation vector.

    The reply logit is affine in value at each price. Factor its two value
    slopes out of the loop instead of building a ticks x draws x features cube.
    """
    beta = model[0]
    prices = (grid - 6e6) / 1e6
    value = (v - 6e6) / 1e6
    offsets = (
        beta[0] + prices * beta[1] + beta[6] * (stage == 2) + beta[7] * (stage == 3)
    )
    own = offsets + beta[3] + prices * beta[4]
    rival_v = value * beta[2]
    own_v = value * (beta[2] + beta[5])
    # The odds factor into one term per value and one per bid tick.
    # Keep the direct evaluation for unusually large opposing logits.
    factored = all(np.max(np.abs(a)) < 350 for a in (own_v, rival_v, offsets, own))
    if factored:
        own_v, rival_v, offsets, own = (
            np.exp(-a) for a in (own_v, rival_v, offsets, own)
        )
    follow, win_mass, acquired, lost, passed = np.empty((5, n))
    continuation = np.zeros(len(v))
    raw = np.empty_like(continuation)
    hazard_row = np.empty_like(continuation)

    def probability(slope, offset):
        if factored:
            np.multiply(slope, offset, out=hazard_row)
        else:
            np.add(slope, offset, out=hazard_row)
            np.negative(hazard_row, out=hazard_row)
            np.exp(hazard_row, out=hazard_row)
        hazard_row[:] += 1.0
        return np.reciprocal(hazard_row, out=hazard_row)

    with np.errstate(over="ignore"):
        for j in range(len(grid) - 1, -1, -1):
            if j < n:
                if j == len(grid) - 1:
                    follow[j] = lost[j] = 0.0
                    win_mass[j] = w.sum()
                    acquired[j] = v @ w
                else:
                    reply = probability(own_v, own[j])
                    # Subtract before weighting, including for near-certain replies.
                    np.subtract(1.0, reply, out=raw)
                    raw *= w
                    reply *= w
                    follow[j] = reply.sum()
                    lost[j] = reply @ continuation
                    win_mass[j] = raw.sum()
                    acquired[j] = raw @ v
            np.subtract(grid[j] + W.entry, v, out=raw)
            np.maximum(raw, 0, out=raw)
            raw *= 0.25
            np.floor(raw, out=raw)
            if j == len(grid) - 1:
                continuation[:] = raw
            else:
                continuation -= raw
                continuation *= probability(rival_v, offsets[j])
                continuation += raw
            if j + 1 < n:
                passed[j + 1] = continuation @ w
        passed[0] = continuation @ w
    gain = acquired - win_mass * grid[:n] + lost - passed
    return gain, follow, win_mass, acquired, passed, lost


def evaluate(model, v, w, stage, mean):
    base = ceiling(mean, W)
    # Evaluate the last bid we would be willing to make at each reached tick.
    # Don't extrapolate speculative bids above both the mean and local history.
    hi = min(W.max_bid, max(base, model[2]))
    prices = np.arange(W.start, hi + 1, W.increment)
    if not len(prices):
        return None
    # Let rivals keep trading after a pass or an overbid. Include their entry
    # in loss sharing. Our own paid fees are sunk under both actions.
    grid = np.arange(W.start, min(W.max_bid, hi + 8 * W.increment) + 1, W.increment)
    n = len(prices)
    # Use the scalar-logit recurrence for large candidate sets. Tiny
    # histograms are faster with the original vectorized implementation.
    if len(v) > 128:
        gain, follow, win_mass, acquired, passed, lost = candidate_moments(
            model, grid, n, v, w, stage
        )
    else:
        q = hazard(model, grid[:, None], v[None, :], stage, False)
        refund = np.maximum(0, grid[:, None] + W.entry - v) // 4
        for i in range(len(grid) - 2, -1, -1):
            refund[i] += q[i] * (refund[i + 1] - refund[i])
        stop = np.vstack([refund[0], refund[: n - 1]])
        reply = hazard(model, prices[:, None], v[None, :], stage, True)
        if len(grid) == n:
            reply[-1] = 0.0
        lose = refund[np.minimum(np.arange(n) + 1, len(grid) - 1)]
        won = 1 - reply
        gain = (won * (v - prices[:, None]) + reply * lose - stop) @ w
        follow = reply @ w
        win_mass = won @ w
        acquired = (won * v) @ w
        passed = stop @ w
        lost = (reply * lose) @ w
    # An upper limit, not a jump instruction. Do not cross an unprofitable
    # tick to collect a speculative rebate beyond it.
    bad = np.flatnonzero(gain <= 0)
    idx = int(bad[0]) if len(bad) else n
    cap = int(prices[idx - 1]) if idx else 0
    i = min(idx, n - 1) if cap < base else max(idx - 1, 0)
    def details(j):
        return dict(
            price=int(prices[j]),
            follow=round(float(follow[j]), 5),
            ifWon=round(float(acquired[j] / max(win_mass[j], 1e-15))),
            extra=round(float(gain[j])),
            passRefund=round(float(passed[j])),
            followRefund=round(float(lost[j])),
        )

    row = dict(cap=cap, old=base, games=model[1], **details(i))
    # The headline edge may describe the NEXT rejected tick. Always test
    # the gain at the actual proposed cap when deciding if a raise is weak.
    if idx and gain[idx - 1] <= W.increment * .05:
        row["marginal"] = details(idx - 1)
    return row


def stabilize(edge, prior, scope, now):
    """Confirm only small positive one-tick raises on unchanged evidence."""
    cap = edge["cap"]
    if prior and prior[0] == scope and edge.get("marginal"):
        _, last, since = prior
        if cap == (last + W.increment if last else W.start):
            since = now if since is None else since
            if now - since < 1.5:
                held = dict(edge, **edge["marginal"], pendingCap=cap, cap=last)
                return held, (scope, last, since)
    return edge, (scope, cap, None)


def quote(market, hist, stage):
    if getattr(market, "rules", None) != W:
        return None
    model = getattr(market, "auction_edge", None)
    if model is None or stage not in (2, 3, 4) or not hist:
        return None
    if "_candidates" not in hist and not (hist.get("mass") and hist.get("step")):
        return None
    if not np.isfinite(hist.get("mean", np.nan)):
        return None
    try:
        if "_candidates" not in hist:
            return evaluate(model, *posterior(hist), stage, hist["mean"])
        # Only the short-lived private decision can cache this result. A
        # journal histogram must never retain the model or candidate arrays.
        cached = hist.get("_edge")
        if not cached or cached[0] is not model or cached[1] != stage:
            row = evaluate(model, *posterior(hist), stage, hist["mean"])
            cached = hist["_edge"] = (model, stage, row)
        return cached[2].copy() if cached[2] else None
    except (TypeError, KeyError, ValueError, ArithmeticError):
        return None
