"""Dynamic box proposals on the existing solver's support, using pre-game statistics only."""

import numpy as np
from game_rules import ITEMS, NEWCOMER_RULES, P, WEALTHY
from grid_geometry import W, packed_prefix, rect

from .venue import GRADE, PRICE, SHAPES, SIZE
from .work import checkpoint

MODEL_PATH = P / "models" / "position_pressure.npz"

# V6 state in coins per remaining cell, including the current item.
CUT = np.rint(
    1e4
    * np.array(
        [
            0.10,
            0.20,
            0.35,
            0.65,
            1,
            2,
            3,
            5,
            7,
            10,
            11,
            12,
            14,
            16,
            17,
            18,
            20,
            23,
            28,
            40,
        ]
    )
).astype(int)
PHASE = [6, 20, 50]
N = len(ITEMS)
K = len(CUT) + 1
S = len(SHAPES)
GROUP = GRADE * S + SIZE
COST = np.r_[PRICE, 0]
AREA = np.array([w * h for _, _, w, h, _ in ITEMS] + [0])
# These only describe grades, areas and item counts. Other facts may
# depend on the identity of *any* object, including through tied maxima.
STRUCTURE = frozenset((8001, 8102, 8103, 8104, 8105, 8106, *range(8201, 8207)))


def sequence(rows):
    """Sort [x, y, id] by anchor and reject partial/noncompact training boards."""
    items = sorted(rows, key=lambda t: W * t[1] + t[0])
    mask = 0
    for x, y, j in items:
        if not 0 <= j < N:
            return None
        bits = rect(x, y, *ITEMS[j][2:4])
        if mask & bits:
            return None
        mask |= bits
    if 90 <= mask.bit_count() <= 118 and packed_prefix(mask):
        return tuple(t[2] for t in items)


def _state(v, a):
    return np.searchsorted(PHASE, a, "right") * K + np.searchsorted(
        CUT, v / np.maximum(1, a), "right"
    )


def _suffix(x):
    return np.cumsum(x[..., ::-1], axis=-1)[..., ::-1]


def fit(room, boxes):
    """boxes contains sorted full inventories and confidence weights from one venue.
    Matched shuffles keep total price, per-grade counts, sizes and SKU frequencies.
    They expose the order signal beyond an exchangeable packing model.
    """
    if room not in (WEALTHY.name, NEWCOMER_RULES.name) or len(boxes) < 40:
        return None
    rng = np.random.default_rng(51685)
    tables = np.zeros((2, 4 * K, N))
    for ids, confidence in boxes:
        js = np.asarray(ids, int)
        sizes = SIZE[js]
        # Four null permutations, each conditional on the same exact geometry.
        samples = np.tile(js, (5, 1))
        for s in np.unique(sizes):
            ix = np.flatnonzero(sizes == s)
            if len(ix) > 1:
                idx = np.argsort(rng.random((4, len(ix))), axis=1)
                samples[1:, ix] = js[ix][idx]
        state = _state(_suffix(PRICE[samples]), _suffix(AREA[js]))
        np.add.at(tables[0], (state[0], js), confidence)
        np.add.at(tables[1], (state[1:], samples[1:]), confidence / 4)
    # Shrink grade probabilities at fixed shape to the common state prior.
    g = np.zeros((2, 4 * K, S, 5))
    for j in range(N):
        g[:, :, SIZE[j], GRADE[j]] += tables[:, :, j]
    marginal = g.sum(2)
    marginal = (marginal + 0.5) / (marginal.sum(-1, keepdims=True) + 2.5)
    prob = (g + 14 * marginal[:, :, None, :]) / (g.sum(-1, keepdims=True) + 14)
    log_ratio = np.log(prob[0] / prob[1]).clip(-1, 1)
    # Within a fixed quality and oriented shape, use V6's phase backoff.
    counts = tables[0]
    base = counts.reshape(4, K, N).sum(0) + 0.1
    for key in np.unique(GROUP):
        ix = GROUP == key
        base[:, ix] /= base[:, ix].sum(1, keepdims=True)
    sku = counts + 12 * np.tile(base, (4, 1))
    return dict(room=room, n=len(boxes), log=log_ratio, sku=sku)


def bind(bank, model):
    """Explicit, venue-checked attachment. Never enable a stale model on a rebind."""
    vars(bank).pop("pressure", None)
    if model is None:
        return
    if (
        bank.room not in (WEALTHY.name, NEWCOMER_RULES.name)
        or model["room"] != bank.room
    ):
        raise ValueError("动态先验场次不符")
    log = np.asarray(model["log"], float)
    sku = np.asarray(model["sku"], float)
    if (
        log.shape != (4 * K, S, 5)
        or sku.shape != (4 * K, N)
        or not np.isfinite(log).all()
        or not np.isfinite(sku).all()
        or np.any(sku <= 0)
        or np.any(sku > 1e12)
        or np.any(abs(log) > 1)
        or type(model["n"]) is not int
        or model["n"] < 40
    ):
        raise ValueError("动态先验无效")
    bank.pressure = dict(model, log=log, sku=sku)


def _choices(model):
    """Sorted, disjoint CDF intervals allow one vectorized search per step."""
    order = np.argsort(GROUP, kind="stable")
    groups = GROUP[order]
    cdf = model["sku"][:, order].copy()
    for g in np.unique(groups):
        ix = groups == g
        v = cdf[:, ix].cumsum(1)
        cdf[:, ix] = g + v / v[:, -1:]
    return order, (cdf + np.arange(len(cdf))[:, None] * (5 * S)).ravel()


def redraw(model, ids, at, tiles, facts, seed):
    """Resample half the identity replicas, conditioned on fixed grades and shapes.
    Each proposal supplies a provisional budget. Recompute pressure after every
    draw, retaining the original for locked, observed, or price-coupled slots.
    """
    if (
        not tiles
        or not facts.keys() <= STRUCTURE
        or len(ids) % 12
        or at.shape != ids.shape
        or any(not t.get("w") or t.get("region") or "topCell" in t for t in tiles)
    ):
        return ids, 0
    visible = np.zeros(121, bool)
    visible[-1] = True
    for t in tiles:
        visible[t["x"] + W * t["y"]] = True
    if np.any((at < 0) != (ids == N)) or np.any(at >= 120) or np.any(at < -1):
        return ids, 0
    order, cdf = _choices(model)
    rng = np.random.default_rng(seed + 7421)
    new = ids.copy()
    idx = np.arange(1, len(ids), 2)
    count = 0
    for start in range(0, len(idx), 4096):
        rows = idx[start : start + 4096]
        cols = np.argsort(np.where(at[rows] < 0, 120, at[rows]), axis=1)
        budget = COST[ids[rows]].sum(1)
        free = AREA[ids[rows]].sum(1)
        for k, col in enumerate(cols.T):
            if k % 8 == 0:
                checkpoint()
            js = ids[rows, col]
            mask = ~visible[at[rows, col]]
            if mask.any():
                j = js[mask]
                state = _state(budget[mask], free[mask])
                origin = state * (5 * S) + GROUP[j]
                # Adding a float to a large offset can round up to the next bucket.
                draws = np.minimum(
                    origin + rng.random(len(j)), np.nextafter(origin + 1.0, origin)
                )
                pick = order[np.searchsorted(cdf, draws, side="right") % N]
                if not np.array_equal(GROUP[pick], GROUP[j]):
                    raise ValueError("候选藏品品质或尺寸不符")
                new[rows[mask], col[mask]] = pick
                count += len(j)
            budget -= COST[new[rows, col]]
            free -= AREA[js]
    return new, count


def log_odds(model, ids, at):
    """Integrate over solver paths. No second draw of grade or count marginals.
    Each candidate's own total hypothesizes a budget. At the next anchor
    subtract the cost and area already placed from these hypothetical totals.
    """
    result = np.zeros(len(ids))
    for start in range(0, len(ids), 2048):
        checkpoint()
        sl = slice(start, start + 2048)
        idx = np.argsort(np.where(at[sl] < 0, 120, at[sl]), axis=1)
        js = np.take_along_axis(ids[sl], idx, axis=1)
        state = _state(_suffix(COST[js]), _suffix(AREA[js]))
        safe = np.minimum(js, N - 1)
        factors = model["log"][state, SIZE[safe], GRADE[safe]]
        result[sl] = np.where(js < N, factors, 0).sum(1)
    return result


def condition(model, p, evidence):
    """Change the probability of legal ordered paths once. Never revive structural zeros."""
    from .box_law import _replace

    if (
        not p
        or not evidence.tiles
        or p.get("pressure")
        or not p.get("ordered")
        or p.get("cellPrice")
        or p.get("room") != model["room"]
        or p.get("layouts", 0) < 5
        or p.get("ess", 0) < 10
    ):
        return p
    at = p.get("at")
    ids = getattr(p.get("source"), "ids", None)
    w = p["w"]
    if (
        ids is None
        or at is None
        or ids.shape != at.shape
        or len(ids) != len(w)
        or len(w) % 12
    ):
        return p
    hit = w > 0
    if np.any((at[hit] < 0) != (ids[hit] == N)):
        return p
    log = log_odds(model, ids[hit], at[hit])
    if not np.isfinite(log).all() or np.ptp(log) < 1e-9:
        return p
    old = w[hit]
    # Correlated steps and a finite pool warrant tempering. Back off before
    # spending over 20% of either form of effective support.
    log = np.clip(log - old @ log, -3.0, 3.0)
    mass = w.reshape(-1, 12).sum(1)
    strength = 0.5 * model["n"] / (model["n"] + 80)
    for _ in range(5):
        m = np.zeros_like(w, dtype=float)
        m[hit] = old * np.exp(log * strength)
        m /= m.sum()
        by_layout = m.reshape(-1, 12).sum(1)
        if 0.8 * (m @ m) <= w @ w and 0.8 * (by_layout @ by_layout) <= mass @ mass:
            updated = _replace(
                dict(p, pressure=dict(n=model["n"], strength=float(strength))),
                m,
                evidence,
                p,
            )
            if updated is not p:
                return updated
        strength *= 0.5
    return p


def load_snapshot(bank, filename, match, *, reader=None):
    """Load numeric tables only for matches after this venue’s training cutoff."""
    from game_rules import CURRENT_FROM

    bind(bank, None)
    if reader is not None:
        reader.position_model = None
    if not filename or bank.room not in (WEALTHY.name, NEWCOMER_RULES.name):
        return False
    day = str(match or "")[:8]
    if len(day) != 8 or not day.isdigit():
        return False
    prefix = "wealthy" if bank.room == WEALTHY.name else "newcomer"
    with np.load(filename, allow_pickle=False) as data:
        if (
            str(data["economy"]) != CURRENT_FROM
            or str(data["format"]) != "pressure-v1"
            or not np.array_equal(data["cut"], CUT)
            or not np.array_equal(data["phase"], PHASE)
            or not np.array_equal(data["catalogue"], np.asarray(ITEMS, dtype=str))
        ):
            raise ValueError("动态先验与当前图鉴或版本不符")
        through = str(data[prefix + "_through"])
        if (
            len(through) != 8
            or not through.isdigit()
            or through < CURRENT_FROM
            or through >= day
        ):
            return False
        # Validate both parts before attaching either. The residual is only
        # needed on the quoting side, never in a worker or a peer request.
        if reader is not None:
            from .position import load

            position = load(data, prefix, bank.room)
            if position is None:
                raise ValueError("缺少终拍位置校准模型")
        bind(
            bank,
            dict(
                room=str(data[prefix + "_room"]),
                n=int(data[prefix + "_n"]),
                log=data[prefix + "_log"],
                sku=data[prefix + "_sku"],
            ),
        )
        if reader is not None:
            reader.position_model = position
    return True


def bind_default(reader, match):
    """Use dynamic proposals in both venues and final calibration only in newcomer."""
    from zipfile import BadZipFile

    bank = reader.bank
    vars(bank).pop("pressure_error", None)
    try:
        load_snapshot(bank, MODEL_PATH, match, reader=reader)
        # Keep joint snapshot validation and the proposal model. Wealthy
        # final bids use the unadjusted posterior, including after preloads.
        if bank.room == WEALTHY.name:
            reader.position_model = None
    except (
        OSError,
        ValueError,
        TypeError,
        EOFError,
        KeyError,
        OverflowError,
        BadZipFile,
    ) as error:
        bank.pressure_error = type(error).__name__
