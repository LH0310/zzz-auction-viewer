"""Catalogue proposals for intersecting sums, counts and incomplete reveals.

Partition hidden items by their earliest constraint. An item is drawn once
and contributes to every later group in which it occurs. Budget exhaustion
is not a contradiction: the caller retains the spatial sampler.
"""

from functools import lru_cache
from random import Random

import numpy as np
from game_rules import GRADES, ITEMS

from .counts import CountPrior
from .joint_search import AREA, CAT, EMPTY, GRADE, PRICE, draw, extend, poisson
from .spatial import free_mask, positions, rect
from .work import checkpoint

SHAPES = [tuple(t[2:4]) for t in ITEMS]
REAL = AREA > 0


def domains(layout, tiles, counts, closed):
    complete = getattr(layout, "complete_categories", ())
    allowed = REAL & ~np.isin(CAT, tuple(complete)) & ~np.isin(GRADE, tuple(closed))
    exact = {g: sum(t.get("q") == g for t in tiles) for g in counts}
    if any(exact[g] > counts[g] for g in counts):
        return
    saturated = {g for g in counts if counts[g] == exact[g]}
    unknown = ~np.isin(GRADE, tuple(saturated | set(closed)))
    free = free_mask(tiles)
    shapes = {wh: positions(free, *wh) for wh in set(SHAPES)}
    hidden = allowed & unknown & np.array([bool(shapes[wh]) for wh in SHAPES] + [False])
    visible = []
    marks = {}
    for j, t in enumerate(tiles):
        loc = t["x"] + 12 * t["y"]
        if t.get("w"):
            shape = {(t["w"], t["h"])}
        else:
            bits = free | (1 << loc)
            choices = {}
            for wh in shapes:
                m = positions(bits, *wh) & (1 << loc)
                if m:
                    choices[wh] = m
            marks[j] = choices
            shape = set(choices)
        pool = np.array(
            [
                i
                for i, (g, c, w, h, p) in enumerate(ITEMS)
                if (w, h) in shape
                and t.get("itemId", i) == i
                and (g == t["q"] if t.get("q") else unknown[i])
                and (c == t["c"] if t.get("c") else c not in complete)
            ],
            int,
        )
        if not len(pool):
            return
        visible.append(pool)
    return hidden, visible, marks, free


def _tables(top, scale, fixed, pool, rate, cap, mu):
    dp = [np.zeros(top + 1)]
    dp[0][0] = 1.0
    for domain in fixed:
        checkpoint()
        dp.append(extend(dp[-1], domain, rate, scale) / rate[domain].sum())
    for _ in range(cap):
        checkpoint()
        dp.append(extend(dp[-1], pool, rate, scale) / mu)
    return dp


@lru_cache(maxsize=2)
def _cached_tables(top, scale, fixed_ids, pool_ids, rate_bytes, cap, mu):
    # Rebuild from immutable keys. Only completed, deterministic tables survive.
    fixed = [np.frombuffer(ids, dtype=np.intp) for ids in fixed_ids]
    pool = np.frombuffer(pool_ids, dtype=np.intp)
    rate = np.frombuffer(rate_bytes, dtype=np.float64)
    tables = _tables(top, scale, fixed, pool, rate, cap, mu)
    for table in tables:
        table.flags.writeable = False
    return tuple(tables)


def _residual_tables(top, scale, fixed, pool, rate, cap, mu):
    # Two entries of at most 2 MiB each per process. Never cache sample rows.
    checkpoint()
    if (top + 1) * (1 + cap + len(fixed)) > 262144 or rate.dtype != np.float64:
        return _tables(top, scale, fixed, pool, rate, cap, mu)
    return _cached_tables(
        top, scale, tuple(np.asarray(p, dtype=np.intp).tobytes() for p in fixed),
        np.asarray(pool, dtype=np.intp).tobytes(), rate.tobytes(), cap, mu,
    )


def residual(scope, fixed, pool, rate, count, paid, rng, cap, exact=None):
    """Convolve mandatory slots, then Poisson extras. Draw conditional on
    the residual amount using the same tables in reverse."""
    mu = float(rate[pool].sum())
    if not mu:
        cap = 0
    count = count + len(fixed)
    goals = np.array([scope.goal(i) for i in range(int(count.max()) + cap + 1)], object)
    goals = np.array([-1 if g is None else g for g in goals], np.int64)
    if exact is not None:
        goals[np.arange(len(goals)) != exact] = -1
    prices = PRICE[np.concatenate([pool] + fixed)]
    scale = int(np.gcd.reduce(prices)) or 1
    # A one-cell mean or category subtotal may require a subtotal above 3M on a 50-coin
    # lattice. Use spare table capacity without increasing the cell budget.
    rows = 1 + cap + len(fixed)
    limit = 60000
    if (scope.axis == 5 and scope.mean is not None) or (
        scope.axis == 3 and scope.mean is None and goals.max() > limit * scale
    ):
        limit = max(limit, min(120000, 2500000 // rows - 1))
    top = min(limit, int(goals.max()) // scale)
    if top < 0 or rows * (top + 1) > 2500000:
        return
    dp = _residual_tables(top, scale, fixed, pool, rate, cap, mu)
    weights = []
    for k in range(cap + 1):
        checkpoint()
        table = dp[len(fixed) + k]
        diff = goals[count + k] - paid
        valid = (diff >= 0) & (diff <= top * scale) & (diff % scale == 0)
        weights.append(
            np.where(valid, table[np.clip(diff // scale, 0, top)] * poisson(mu, k), 0)
        )
    if rng is None:
        return np.sum(weights, axis=0)
    cdf = np.cumsum(weights, axis=0)
    keep = np.flatnonzero(cdf[-1] > 0)
    if not len(keep):
        return
    mass = cdf[-1, keep]
    k = (cdf[:, keep] <= rng.random(len(keep)) * mass).sum(0)
    k = np.minimum(k, cap)
    out = np.full((len(keep), len(fixed) + k.max()), EMPTY, np.uint16)
    rest = (goals[count[keep] + k] - paid[keep]) // scale
    for i in reversed(range(out.shape[1])):
        checkpoint()
        rows = np.flatnonzero(k + len(fixed) > i)
        domain = fixed[i] if i < len(fixed) else pool
        out[rows, i] = draw(domain, rate, dp[i], rest[rows], rng, scale)
        rest[rows] -= PRICE[out[rows, i]] // scale
    if rest.any():
        return
    return keep, out, mass


def place(tiles, marks, free, ids, rng):
    from .placement import place as native_place
    if type(rng) is Random:
        result=native_place(tiles,marks,free,ids,rng)
        if result is not None:return result
    at = np.full(ids.shape, -1, np.int16)
    at[:, : len(tiles)] = [t["x"] + 12 * t["y"] for t in tiles]
    accepted = []
    for row, line in enumerate(ids):
        if row % 32 == 0:
            checkpoint()
        space = free
        for j in sorted(marks, key=lambda j: -AREA[line[j]]):
            wh = SHAPES[line[j]]
            opts = marks[j][wh] & positions(space | (1 << int(at[row, j])), *wh)
            if not opts:
                break
            loc = (
                (opts & -opts).bit_length() - 1
                if rng.randrange(2)
                else opts.bit_length() - 1
            )
            at[row, j] = loc
            space &= ~rect(loc % 12, loc // 12, *wh)
        else:
            for j in np.argsort(-AREA[line[len(tiles) :]]) + len(tiles):
                if line[j] == EMPTY:
                    accepted.append(row)
                    break
                wh = SHAPES[line[j]]
                opts = positions(space, *wh)
                if not opts:
                    break
                loc = (
                    (opts & -opts).bit_length() - 1
                    if rng.randrange(2)
                    else opts.bit_length() - 1
                )
                at[row, j] = loc
                space &= ~rect(loc % 12, loc // 12, *wh)
            else:
                accepted.append(row)
    return np.array(accepted, int), at


def condition_visible(scopes, owner, visible, hidden, rate, deferred, ids, rng, cap):
    # First axis is disjoint. Enumerate visible contributions, not complete
    # boxes: only the cost within that axis distinguishes two catalogue IDs.
    end = sum(s.axis == 3 for s in scopes)
    if not end:
        return False
    buckets = {}
    volume = 1
    for j, pool in enumerate(visible):
        group = np.minimum(owner[pool], end)
        if np.ptp(group) == 0:
            continue
        table = {}
        for g, i in zip(group, pool):
            key = (g, PRICE[i] if g < end else 0)
            table.setdefault(key, []).append(i)
        volume *= len(table)
        if volume > 150000:
            return False
        buckets[j] = table
    if not buckets or volume * (end + len(buckets)) > 2_000_000:
        return False
    steps = np.arange(volume)
    prior = np.ones(volume)
    count = np.zeros((end, volume), int)
    paid = np.zeros_like(count)
    codes = {}
    for j, table in buckets.items():
        checkpoint()
        ix = steps % len(table)
        codes[j] = ix
        steps = steps // len(table)
        g, p = np.asarray(list(table)).T
        prior *= np.array([rate[pool].sum() for pool in table.values()])[ix]
        rows = np.flatnonzero(g[ix] < end)
        count[g[ix[rows]], rows] += 1
        paid[g[ix[rows]], rows] += p[ix[rows]]
    for k in range(end):
        # The exact likelihood of every hidden completion for this subtotal.
        pool = np.flatnonzero(hidden & (owner == k))
        mass = residual(
            scopes[k],
            [visible[j] for j in deferred[k]],
            pool,
            rate,
            count[k],
            paid[k],
            None,
            cap,
        )
        if mass is None:
            return False
        prior *= mass
    if not prior.sum() > 0:
        return False
    choice = rng.choice(volume, len(ids), p=prior / prior.sum())
    for j, table in buckets.items():
        ix = codes[j][choice]
        for k, pool in enumerate(table.values()):
            rows = np.flatnonzero(ix == k)
            if len(rows):
                ids[rows, j] = rng.choice(
                    pool, len(rows), p=rate[pool] / rate[pool].sum()
                )
    return True


def cross_area(plan):
    """Overlapping mean constraints with additional structural evidence."""
    extra = set(plan.facts) - set(plan.prices) - set(range(8201, 8207))
    return (
        8002 not in plan.facts
        and bool(extra)
        and extra <= {8001, 8102, 8103, 8104, 8105, 8106}
        and bool(plan.category)
        and sum(s.mean is not None for s in plan.scopes) >= 2
    )


def _draw_cdf(cuts, rng):
    # Roundoff with tiny evidence mass must never select a zero-mass tail.
    u = np.minimum(rng.random(cuts.shape[1]) * cuts[-1], np.nextafter(cuts[-1], 0))
    return (cuts <= u).sum(0)


def fill_area(ids, weight, group, pool, rate, goal, count, rng):
    """Condition the remaining independent Poisson draws on cells and count.

    dp[n,a] includes the Poisson count probability. Backward sampling
    draws each SKU once and leaves the joint evidence mass on the row.
    """
    if not 0 <= goal <= 120:
        return
    used = group[ids]
    cells = goal - (AREA[ids] * used).sum(1)
    mass = np.bincount(AREA[pool], weights=rate[pool])
    sizes = np.flatnonzero(mass)
    dp = np.zeros((goal + 1, goal + 1))
    dp[0, 0] = np.exp(-mass.sum())
    for n in range(1, goal + 1):
        for s in sizes:
            if s <= goal:
                dp[n, s:] += dp[n - 1, :-s] * (mass[s] / n)
    if count is None:
        prob = dp.sum(0)[cells.clip(0)]
    else:
        n = count - used.sum(1)
        prob = dp[n.clip(0, goal), cells.clip(0)] * ((n >= 0) & (n <= goal))
    keep = np.flatnonzero((cells >= 0) & (prob > 0))
    if not len(keep):
        return
    cells = cells[keep]
    if count is None:
        cuts = dp.cumsum(0)[:, cells]
        n = _draw_cdf(cuts, rng)
    else:
        n = n[keep]
    extra = np.full((len(n), int(n.max())), EMPTY, np.uint16)
    for j in range(extra.shape[1]):
        checkpoint()
        rows = np.flatnonzero(n > j)
        diff = cells[rows] - sizes[:, None]
        cuts = np.cumsum(
            mass[sizes, None] * dp[n[rows] - j - 1, diff.clip(0)] * (diff >= 0), axis=0
        )
        pick = sizes[_draw_cdf(cuts, rng)]
        cells[rows] -= pick
        for s in np.unique(pick):
            choices = pool[AREA[pool] == s]
            ix = rows[pick == s]
            extra[ix, j] = rng.choice(choices, len(ix), p=rate[choices] / mass[s])
    return np.column_stack((ids[keep], extra)), weight[keep] * prob[keep]


def propose(layout, tiles, plan, seed, samples, closed=""):
    counts = {
        GRADES[k - 8202]: int(v) for k, v in plan.facts.items() if 8202 <= k <= 8206
    }
    if (
        (not tiles and not getattr(layout, "preview_rank", False))
        or len(tiles) > 120
        or any(t.get("region") or t.get("topCell") is not None for t in tiles)
    ):
        return
    if (
        not plan.scopes
        or 8002 in plan.facts
        or (
            set(plan.facts) - set(plan.prices) - set(range(8201, 8207))
            and not cross_area(plan)
            # A random highest-grade price can be checked after generating
            # the complete inventory. Bank.evaluate applies matches / ties.
            and not (getattr(layout, "preview_rank", False)
                     and set(plan.facts) - set(plan.prices) - set(range(8201, 8207)) <= {8401, 8402, 8102, 8103, 8104, 8105, 8106})
        )
    ):
        return
    data = domains(layout, tiles, counts, closed)
    if not data:
        return
    hidden, visible, marks, free = data
    rng = np.random.default_rng(seed)
    observed = [sum(t.get("q") == g for t in tiles) for g in GRADES]
    means = CountPrior(layout, observed, counts, observed, {}, 120).means()
    rate = np.r_[
        layout.freq * np.array([max(0.05, means[GRADES.index(x[0])]) for x in ITEMS]),
        0.0,
    ]
    # Exponential tilt on an exact count cancels after conditioning.
    for g, goal in counts.items():
        if goal > observed[GRADES.index(g)]:
            rate[GRADE == g] *= 0.8
    if np.any(rate[:-1] <= 0):
        return
    n = min(16384, max(4096, samples * 12))
    tilt = None
    # A separate pilot only learns where to propose. Its rows never
    # contribute prices, ESS, layout counts or card quotes.
    dense = (getattr(layout, "preview_rank", False) and samples > 672
             and sum(8500 <= k < 8600 for k in plan.facts) >= 7)
    if not dense and plan.category and any(s.axis == 5 for s in plan.scopes):
        pilot = numeric(plan, counts, hidden, visible, free, rate, rng, 8192, True)
        if pilot is not None:
            tilt = guide(*pilot)
    if tilt is not None:
        rate = rate * tilt
        n = max(n, 8192)
    else:
        # Preserve the baseline seed when no guide is used.
        rng = np.random.default_rng(seed)
    result = numeric(plan, counts, hidden, visible, free, rate, rng, n, False, dense=dense)
    if result is None:
        return
    ids, weight, left = result

    for key, goal in plan.facts.items():
        if 8102 <= key <= 8105:
            grade = GRADES[key - 8101]
            group = GRADE == grade
            result = fill_area(
                ids,
                weight,
                group,
                np.flatnonzero(left & group),
                rate,
                int(goal),
                counts.pop(grade, None),
                rng,
            )
            if result is None:
                return
            ids, weight = result
            left &= ~group
    for g, goal in list(counts.items()) + [(None, plan.facts.get(8201))]:
        checkpoint()
        group = GRADE == g if g else REAL
        pool = np.flatnonzero(left & group)
        left &= ~group
        mu = float(rate[pool].sum())
        if goal is not None:
            count = int(goal) - group[ids].sum(1)
            keep = np.flatnonzero(
                (count >= 0) & (count <= free.bit_count()) & ((count == 0) | (mu > 0))
            )
            if not len(keep):
                return
            ids, count, weight = ids[keep], count[keep], weight[keep]
            weight *= np.array([poisson(mu, k) for k in range(int(count.max()) + 1)])[
                count
            ]
        else:
            count = rng.poisson(mu, len(ids))
        if mu:
            extra = rng.choice(pool, (len(ids), int(count.max())), p=rate[pool] / mu)
            extra[np.arange(extra.shape[1]) >= count[:, None]] = EMPTY
            ids = np.column_stack((ids, extra))
    if tilt is not None:
        # Each visible draw and hidden Poisson intensity was multiplied
        # by tilt once. The other normalizers are constant within this batch.
        weight /= tilt[ids].prod(1)
    area = AREA[ids].sum(1)
    weight *= layout.occupancy_weight(area)
    if 8106 in plan.facts:
        # Only prune impossible ties. Bank applies the random tie likelihood.
        rank = np.array([GRADES.index(t[0]) for t in ITEMS] + [-1])[ids]
        weight *= ((rank == rank.max(1)[:, None]) & (AREA[ids] == plan.facts[8106])).any(1)
    keep = np.flatnonzero((area <= 120) & (weight > 0))
    ids, weight = ids[keep], weight[keep]
    ix, at = place(tiles, marks, free, ids, Random(int(seed)))
    ix = ix[: len(ix) // 12 * 12]
    if len(ix) < 60:
        return
    w = weight[ix]
    if not np.isfinite(w.sum()) or w.sum() <= 0:
        return
    if w.sum() ** 2 < 10 * (w @ w):
        return
    return ids[ix], w / w.sum(), at[ix]


def numeric(plan, counts, hidden, visible, free, rate, rng, n, pilot, *, dense=False):
    ids = np.full((n, len(visible)), EMPTY, np.uint16)
    weight = np.ones(n)
    scopes = sorted(plan.scopes, key=lambda s: {3: 0, 5: 1, 2: 2, 1: 3}[s.axis])
    belongs = [np.array([s.includes(t) for t in ITEMS] + [False]) for s in scopes]
    owner = np.full(EMPTY + 1, len(scopes))
    for i in reversed(range(len(scopes))):
        owner[belongs[i]] = i
    deferred = [[] for s in scopes]
    for j, pool in enumerate(visible):
        i = owner[pool[0]]
        if i < len(scopes) and (owner[pool] == i).all():
            deferred[i].append(j)
        else:
            ids[:, j] = rng.choice(pool, n, p=rate[pool] / rate[pool].sum())
    guided = condition_visible(
        scopes,
        owner,
        visible,
        hidden,
        rate,
        deferred,
        ids,
        rng,
        min(14, free.bit_count()),
    )
    if pilot and guided:
        # Exact visible grouping already integrates these memberships.
        return
    for index, s in enumerate(scopes):
        mask = belongs[index][ids]
        fixed = deferred[index]
        pool = np.flatnonzero(hidden & (owner == index))
        probing = pilot and s.axis == 5
        ans = residual(
            s,
            [visible[j] for j in fixed],
            pool,
            rate,
            mask.sum(1),
            (PRICE[ids] * mask).sum(1),
            rng,
            min(14, free.bit_count()),
            counts.get(GRADES[s.number - 1]) if s.axis == 2 else None,
        )
        if ans is None:
            return
        keep, block, mass = ans
        if probing:
            return ids[keep], weight[keep] * mass, s.number
        ids = ids[keep]
        ids[:, fixed] = block[:, : len(fixed)]
        ids = np.column_stack((ids, block[:, len(fixed) :]))
        weight = weight[keep] if guided and s.axis == 3 else weight[keep] * mass
        if dense and index+1 < len(scopes):
            # Redistribute the remaining budget before the next conditional
            # draw. Do not resample finished inventories or quote these rows.
            total = weight.sum()
            if not np.isfinite(total) or total <= 0:
                return
            weight /= total
            if (weight @ weight) * n > 4:
                cuts = np.cumsum(weight)
                cuts[-1] = 1.
                take = np.searchsorted(cuts, (np.arange(n)+rng.random())/n, side="right")
                ids = ids[take]
                weight = np.full(n, 1/n)
    left = hidden & (owner == len(scopes))
    return ids, weight, left


def guide(ids, weight, area):
    """Fit bounded proposal factors to price-compatible item frequencies.
    Keep positive probability for unseen items and skip diffuse pilots."""

    if not weight.sum() or weight.sum() ** 2 > 0.1 * len(ids) * (weight @ weight):
        return
    tilt = np.ones(EMPTY + 1)
    rows, cols = np.nonzero(AREA[ids] == area)
    if not len(rows):
        return
    ii = ids[rows, cols]
    target = np.bincount(ii, weights=weight[rows] / weight.sum(), minlength=EMPTY + 1)
    pred = np.ones(len(ids))
    for _ in range(8):
        checkpoint()
        base = np.bincount(ii, weights=pred[rows] / pred.sum(), minlength=EMPTY + 1)
        tilt = np.clip(tilt * ((target + 0.03) / (base + 0.03)) ** 0.45, 0.08, 10)
        pred = np.exp(np.bincount(rows, weights=np.log(tilt[ii]), minlength=len(ids)))
    return tilt
