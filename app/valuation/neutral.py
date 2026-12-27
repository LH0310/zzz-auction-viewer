"""Joint count and shape proposal for boards without a price pivot."""

from valuation.work import checkpoint
from collections import defaultdict
from math import comb
from random import Random
import numpy as np
from game_rules import GRADES
from grid_geometry import W, FULL, rect, packed_prefix, starts_at
from .conditioned import Budget, Grades, grade_totals
from .counts import CountPrior, normalized
from .price_guide import Particles
from .venue import SHAPES


def reachability(rest, areas):
    """Bit k indicates that exactly k more cells can be assigned to a grade."""
    reach = {}
    for j in areas:
        layers = [[1]]
        for opts, _, _, area in reversed(rest):
            prev = layers[-1]
            layer = (
                prev + [0] if any(i != j for i, _, _ in opts) else [0] * (len(prev) + 1)
            )
            if any(i == j for i, _, _ in opts):
                for k, bits in enumerate(prev):
                    layer[k + 1] |= bits << area
            layers.append(layer)
        reach[j] = layers
    return reach


def partition(rest, reach, areas, count, path, mass, rng):
    """Fill one path conditional on all remaining grade counts and areas.

    Marginal feasibility bounds are safe even for overlapping options.
    A collision that survives the bounds is rejected, never relaxed.
    """
    # Price pivots may have consumed every item. With no remaining
    # rectangles the loop cannot reject a nonzero residual grade area.
    if not rest and any(areas.values()):
        return 0.0
    pending = areas.copy()
    slots = len(rest)
    for opts, pos, denom, area in rest:
        k = slots - 1
        choices = []
        z = 0.0
        for j, item, q in opts:
            if not count[j]:
                continue
            ok = True
            for grade, left in pending.items():
                v = left - (area if j == grade else 0)
                loc = count[grade] - int(j == grade)
                layer = reach[grade][k]
                if loc > k or v < 0 or not (layer[loc] >> v) & 1:
                    ok = False
                    break
            if not ok:
                continue
            z += q * count[j]
            choices.append((j, item, z))
        if not z:
            break
        u = rng.random() * z
        for j, item, end in choices:
            if u < end:
                break
        mass *= z / (slots * denom)
        count[j] -= 1
        if j in pending:
            pending[j] -= area
        path.append((item, pos))
        slots = k
    else:
        assert not any(count) and not any(pending.values())
        if not 0 < mass < float("inf"):
            raise Budget
        return mass
    return 0.0


def propose(
    layout,
    observed,
    exact,
    lower,
    feasible,
    grade_area,
    reserved,
    need,
    free,
    facts,
    whole,
    n,
    seed,
    proposal,
    packed=False,
):
    rng = Random(seed + 23699)
    ns = np.random.default_rng(seed + 37599)
    marks = {1 << (x + W * y): (g, cat) for g, cat, x, y, wh in need if not wh}
    need = [v for v in need if v[-1]]
    required = sum(marks)
    free |= required
    observed = list(observed)
    for g, cat in marks.values():
        if g:
            observed[GRADES.index(g)] -= 1
    cap = free.bit_count() + len(need)
    law = CountPrior(layout, observed, exact, lower, feasible, cap)
    hist = Grades(law)
    possible = np.array([a[:, 1:].any() for a in law.axes])
    if not possible.any():
        if required or need or not packed_prefix(FULL ^ free):
            raise Budget
        proposal.update(ordered=True, minimum=0)
        return [reserved] * n, np.ones(n)
    mu = law.means()
    pi = normalized(np.where(possible, mu + 0.1, 0.0))
    norm = grade_totals(layout)
    limit = max(
        (w * h for g, c, w, h, x in layout.items if x == facts.get(8402)), default=120
    )
    if any(o[0] * o[1] > limit for o, pos in reserved):
        raise Budget

    def group(wh, g=None, c=None):
        if wh[0] * wh[1] > limit:
            return ()
        row = []
        for j, q in enumerate(GRADES):
            if not possible[j] or (g and g != q):
                continue
            pool = layout.pool(q, c, wh)
            if pool:
                row.append((j, pool[0], pool[0][3] / norm[j]))
        return tuple(row)

    groups = [group(wh) for wh in SHAPES]
    mids = {p: i for i, p in enumerate(sorted(set(marks.values()), key=str), 1)}
    for g, c in mids:
        groups.extend(group(wh, g, c) for wh in SHAPES)

    def code(s, bits):
        hit = bits & required
        if not hit:
            return s
        if not starts_at(bits, hit):
            return None
        return s + len(SHAPES) * mids[marks[hit]]

    mix = [sum(pi[i] * v for i, _, v in opt) for opt in groups]
    visible = len(reserved) + len(need)
    target = None if whole is None else whole - len(reserved)
    areas = {}
    for g, v in grade_area.items():
        known = sum(m[0] * m[1] for m, _ in reserved if layout.items[m[4][0]][0] == g)
        j = GRADES.index(g)
        if possible[j]:
            areas[j] = int(v) - known
        elif known != v:
            raise Budget
    baseline = []
    for g, c, x, y, wh in need:
        row = group(wh, g, c)
        if not row:
            raise Budget
        baseline.append((row, x + y * W, 1.0, wh[0] * wh[1]))
    # A value reported for a uniformly selected largest object certifies
    # a witness somewhere in its tied set. Reject geometries with none
    # *before* choosing which of them receive expensive grade and price draws.
    top = facts.get(8402)
    sampler_mix = mix
    if top is not None:
        eligible = {k for k, row in enumerate(layout.items) if row[4] == top}

        def viable(opts):
            return any(not eligible.isdisjoint(o[4]) for _, o, _ in opts)

        known = [(o[0] * o[1], not eligible.isdisjoint(o[4])) for o, _ in reserved]
        known.extend((a, viable(opts)) for opts, _, _, a in baseline)
        largest, seen = max(known, default=(0, False))
        heights = [x * y for x, y in SHAPES]
        useful = [
            viable(d) and heights[k % len(SHAPES)] >= largest
            for k, d in enumerate(groups)
        ]
        exp = max(1.0, mu.sum() - len(need)) * sum(
            v for flag, v in zip(useful, mix[: len(SHAPES)]) if flag
        )
        # When the witness is rare, overdraw promising shapes. Their
        # likelihood correction includes every occurrence, even below a tie.
        boost = 1.0 if seen else min(8.0, max(1.0, 1.0 / max(exp, 1.0e-9)))
        sampler_mix = [v * boost if ok else v for ok, v in zip(useful, mix)]

        def weight_of(path):
            active = largest
            hit = seen
            ratio = 1.0
            for s, pos in path:
                level = heights[s]
                label = code(s, rect(pos % W, pos // W, *SHAPES[s])) if required else s
                if useful[label]:
                    ratio /= boost
                if level > active:
                    active = level
                    hit = useful[label]
                elif level == active and useful[label]:
                    hit = True
            return ratio if hit else 0.0

    if (
        getattr(layout, "count_strata", False)
        and getattr(layout, "wide", False)
        and sum(mix[: len(SHAPES)]) > 0
        and top is None
        and whole is None
        and not grade_area
        and 8002 not in facts
    ):
        from .layout_prior import stratified_paths

        support = stratified_paths(
            layout, free, mix, required, code, mu, need, visible, n, rng, hist
        )
        proposal["countFirst"] = True
    else:
        # Keep successful first draws unchanged. When none hit an exact
        # count, tilt every transition by the same positive factor. Every
        # accepted path has exactly target-len(need) transitions, so the
        # extra likelihood factor cancels under normalization. Use only the
        # new batch, never pool unnormalized weights across proposals.
        rates = sampler_mix
        for attempt in range(2):
            particles = Particles(
                layout,
                free,
                rates,
                required,
                code,
                None,
                mu.sum() - len(need),
                visible,
                n * 3,
                rng,
                compact=packed and top is None,
            )
            support = defaultdict(float)
            for length, parts in particles.paths.items():
                k = length + len(need)
                if (
                    k >= len(hist.base)
                    or not hist.base[k]
                    or target is not None
                    and k != target
                ):
                    continue
                coef = hist.base[k] / comb(length + visible, length)
                prev = 0.0
                for val, path in parts:
                    m = (val - prev) * coef
                    prev = val
                    if top is not None:
                        m *= weight_of(path)
                    if m:
                        support[path] += m
            if support or target is None or attempt:
                break
            lengths = particles.paths
            total = sum(len(rows) for rows in lengths.values())
            mean = sum(k * len(rows) for k, rows in lengths.items()) / max(total, 1)
            desired = target - len(need)
            if desired <= 0 or not mean:
                break
            checkpoint()
            rate = min(4.0, max(0.075, (desired / mean) ** 1.5))
            rates = [v * rate for v in sampler_mix]
    if not support:
        raise Budget
    keys = list(support)
    probs = normalized(np.array(list(support.values())))
    draw = normalized(np.sqrt(probs))
    cdf = np.cumsum(draw)
    cdf[-1] = 1.0
    indices = np.searchsorted(cdf, (np.arange(n) + rng.random()) / n, side="right")
    stride = 2 if isinstance(keys[0], bytes) else 1
    task = [(len(keys[ix]) // stride + len(need), []) for ix in indices]
    counts, ratios = hist.draw(task, ns)
    from .sampling import grades

    result = grades(indices, keys, counts, ratios, probs, draw, groups, mix,
                    baseline, areas, reserved, required, code, rng, packed=packed)
    if result is not None:
        proposal.update(ordered=True, neutral=True)
        return result
    if stride == 2:
        keys = [tuple(zip(k[::2], k[1::2])) for k in keys]
    paths = []
    weights = []
    space = {}
    for ix, count, base in zip(indices.tolist(), counts.tolist(), ratios.tolist()):
        checkpoint()
        if not base:
            continue
        if ix not in space:
            rest = baseline.copy()
            for s, pos in keys[ix]:
                w, h = SHAPES[s]
                u = code(s, rect(pos % W, pos // W, w, h)) if required else s
                rest.append((groups[u], pos, mix[u], w * h))
            rest.sort(key=lambda r: (len(r[0]), -r[3]))
            reach = reachability(rest, areas)
            space[ix] = rest, reach
        rest, reach = space[ix]
        path = reserved.copy()
        mass = base * probs[ix] / draw[ix]
        mass = partition(rest, reach, areas, count, path, mass, rng)
        if mass:
            paths.append(path)
            weights.append(mass)
    if not paths:
        raise Budget
    proposal.update(ordered=True, neutral=True)
    return paths, weights


def constrain(paths, weights, budget, seed):
    """Fixed-size PPS sampling, with certainty inclusion for heavy paths."""
    if len(paths) <= budget:
        return paths, weights
    weights = np.asarray(weights, float)
    # Equal-weight layouts must consume the same draws on ARM and x86.
    order = np.argsort(-weights, kind="stable")
    w = weights[order]
    # Logically split heavy weights individually; no rejection or clipping.
    tail = w[::-1].cumsum()[::-1]
    k = 0
    while k < budget - 1 and w[k] * (budget - k) > tail[k]:
        k += 1
    m = budget - k
    threshold = tail[k] / m
    if threshold <= 0:
        raise Budget
    cdf = np.cumsum(w[k:] / threshold)
    cdf[-1] = m
    take = np.searchsorted(
        cdf, np.arange(m) + Random(seed + 5393).random(), side="right"
    )
    indices = np.r_[order[:k], order[k + take]]
    return [paths[i] for i in indices], np.r_[w[:k], np.full(m, threshold)]


def price_budget(arrays, plan, n, seed):
    """Choose whole layouts before the expensive category membership solve.

    Cache the shared full proposal. A subsequent mean or subtotal can reuse
    it without inheriting the previous price-specific compression.
    """
    query = plan.scopes
    if n < 224 or len(query) != 1 or query[0].axis != 3 or not query[0].mean:
        return arrays
    ids, weight, at = arrays
    blocks = weight.reshape(-1, 12)[:, 0]
    budget = (5 * n + 13) // 14
    if len(blocks) <= budget:
        return arrays
    keep, mass = constrain(range(len(blocks)), blocks, budget, seed)
    index = (np.array(keep)[:, None] * 12 + np.arange(12)).ravel()
    return ids[index], np.repeat(mass, 12), at[index]
