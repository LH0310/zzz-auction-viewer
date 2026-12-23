"""Optional risk limit on the final bid. Never changes the valuation."""

from decision.final import ceiling

LABELS = {"return": "长期收益", "balanced": "均衡", "steady": "低波动"}
# Exponential utility risk tolerance in units of the room's opening bid.
# This policy is independent of the compute/sampling preference.
TOLERANCE = {"balanced": 6.0, "steady": 1.5}


def limit(cap, mode, rules, v, w):
    """Largest legal bid covered by the certainty equivalent of the box.

    Fees paid before the auction translate both actions equally. Keep the
    existing opponent/rebate ceiling as a separate, binding upper bound.
    """
    if not cap or mode not in TOLERANCE:
        return cap
    import numpy as np

    v = np.asarray(v, dtype=float)
    w = np.asarray(w, dtype=float)
    if v.ndim != 1 or v.shape != w.shape or not len(v):
        return cap
    if not np.isfinite(w).all() or (w < 0).any() or not np.isfinite(v).all():
        return cap
    positive = w > 0
    if not positive.any():
        return cap
    low = v[positive].min()
    if cap <= low or low == v[positive].max():
        return cap
    scale = rules.start * TOLERANCE[mode]
    # Anchor at the cheapest supported item bundle to avoid overflow.
    moment = w @ np.exp(np.minimum(0, (low - v) / scale)) / w.sum()
    if not 0 < moment <= 1:
        return cap
    value = low - scale * np.log(moment)
    return min(cap, ceiling(value, rules))


def apply(reader, info, decision, post, cap):
    mode = getattr(reader, "bid_preference", "return")
    if mode not in TOLERANCE or not cap:
        return cap
    # Prefer the same calibrated draws used to price the final bid.
    if "_candidates" in decision:
        values, weights = decision["_candidates"]
    elif (
        post is not None
        and post.get("_hist") is decision
        and "v" in post
        and "w" in post
    ):
        values, weights = post["v"], post["w"]
    elif decision.get("mass") and decision.get("step") and "point" not in decision:
        from decision.auction_edge import posterior

        values, weights = posterior(decision)
    else:
        return cap
    new = limit(cap, mode, reader.rules, values, weights)
    info["bidPreference"] = dict(mode=mode, label=LABELS[mode], base=cap, cap=new)
    return new
