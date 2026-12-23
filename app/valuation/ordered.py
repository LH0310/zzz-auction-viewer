"""Ordered packing proposal for a confirmed grade reveal.

Return oriented catalogue buckets and origins only. The common sampler
draws item IDs and the same posterior conditions every price and clue.
"""

from bisect import bisect
from functools import lru_cache
from math import comb
from random import Random

import numpy as np
from game_rules import GRADES
from grid_geometry import FULL, H, W, packed_prefix, rect

from .venue import SHAPES

BITS = tuple(rect(0, 0, w, h) for w, h in SHAPES)
ORIGINS = tuple(
    tuple(
        (s, bits << i)
        for s, ((w, h), bits) in enumerate(zip(SHAPES, BITS))
        if i % W + w <= W and i // W + h <= H
    )
    for i in range(W * H)
)


class SearchExhausted(ValueError):
    """The proposal ran out of states or samples, not a proof of contradiction."""


class PartitionLimit(SearchExhausted):
    """The same ambiguous grid exceeds enumeration limits for every seed."""


def normalize(x):
    total = x.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("没有符合已知件数和轮廓的摆法")
    return x / total


STATE_LIMIT = 100_000


@lru_cache(64)
def exceeds_limit(free, end, moves):
    """Count reachable suffixes with bitsets, before allocating price/count arrays.

    The geometry and legal moves completely determine reachability, independent
    of prices, proposed counts or seeds. Keep only the verdict across requests.
    Allow one DFS stack of slack since the recursive cache counts completed nodes.
    """
    from .work import checkpoint
    todo = [free]
    seen = {free}
    while todo:
        mask = todo.pop()
        first = (mask & -mask).bit_length() - 1
        if not mask or first >= end:
            continue
        for bits in moves[first]:
            if bits & ~mask:
                continue
            child = mask ^ bits
            if child not in seen:
                seen.add(child)
                if len(seen) > STATE_LIMIT + W * H + 1:
                    return True
                if not len(seen) % 2048:
                    checkpoint()
                todo.append(child)
    return False


class Completions:
    """Count legal rectangle partitions by number of unknown objects."""

    def __init__(
        self,
        mask,
        n,
        shapes,
        mixture,
        capacity,
        target=None,
        required=0,
        compatible=None,
    ):
        self.start = FULL ^ mask
        self.end = (mask | required).bit_length()
        self.target = target
        if target is not None:
            if target < self.end or target > W * H:
                raise ValueError("已知占格无法覆盖内部空位")
            self.end = target
        self.shapes = shapes
        self.mix = normalize(mixture @ shapes)
        self.by_size = shapes.T.tolist()
        limit = capacity
        stop = np.zeros(limit + 1)
        stop[0] = 1.0
        weights = self.mix.tolist()
        self.paths = {}
        # A point in a large open prefix can defeat the anchored search.
        # Use exactly the same edges as solve. Only preflight sparse boards.
        if required and (self.start & ((1 << self.end)-1)).bit_count() >= 48:
            moves = tuple(tuple(bits for s, bits in origins if weights[s]
                                and not bits & mask
                                and (target is None or bits.bit_length() <= target)
                                and (not compatible or compatible(s, bits)))
                          for origins in ORIGINS[:self.end])
            if exceeds_limit(self.start, self.end, moves):
                raise SearchExhausted("空洞组合过多，等待更多轮廓")

        @lru_cache(None)
        def solve(free):
            if solve.cache_info().currsize > STATE_LIMIT:
                raise SearchExhausted("空洞组合过多，等待更多轮廓")
            first = (free & -free).bit_length() - 1
            if not free or first >= self.end:
                return stop
            total = np.zeros(limit + 1)
            options = []
            for s, bits in ORIGINS[first]:
                if target is not None and bits.bit_length() > target:
                    continue
                if bits & ~free or not weights[s]:
                    continue
                if compatible and not compatible(s, bits):
                    continue
                next_mass = solve(free ^ bits)
                total[1:] += weights[s] * next_mass[:-1]
                options.append((s, bits))
            self.paths[free] = (options, total)
            return total

        try:
            root = solve(self.start)
        finally:
            solve.cache_clear()
            solve = None  # Release the recursive closure and its board immediately.
        if not root.any():
            raise ValueError("没有符合连续摆放约束的组合")
        self.minimum = int(np.flatnonzero(root)[0])
        self.length_cdf = {}
        # Each ordered partition places n visible objects at particular
        # ranks among k+n starts. Under exchangeability a specific set of
        # ranks has probability 1/comb(k+n,k). Omitting this factor rewards
        # breaking a single large cavity into many small objects.
        # Extra hidden objects may still start after the last visible cell.
        self.n = n
        self.root = root
        self.options = {}

    def distribution(self, lengths, prior):
        root = self.root
        n = self.n
        prob = []
        for k in lengths.tolist():
            if k not in self.length_cdf:
                mass = np.zeros(k + 1)
                for extra in range(k + 1):
                    i = k - extra
                    if extra <= (0 if self.target is not None else W * H - self.end):
                        mass[i] = root[i] / comb(n + k, k)
                self.length_cdf[k] = mass.cumsum().tolist()
            prob.append(self.length_cdf[k][-1])
        return normalize(prior * prob)

    def sample(self, order, rng, forced=()):
        cdf = self.length_cdf[len(order)]
        inside = bisect(cdf, rng.random() * cdf[-1])
        order = list(order)
        free = self.start
        path = []
        importance = 1.0
        # Draw grades conditional on the marked locations. Removing known
        # grades before shuffling avoids rejecting most otherwise legal paths.
        if forced:
            for _, k in forced:
                if k not in order:
                    return
                importance *= order.count(k) / len(order)
                order.remove(k)
        remaining = [order.count(g) for g in range(5)]
        for _ in range(len(order) + len(forced)):
            if not free:
                return
            if inside:
                key = free, inside
                if key not in self.options:
                    moves, _total = self.paths[free]
                    cdf = []
                    mass = 0.0
                    for s, bits in moves:
                        child = self.paths.get(free ^ bits)
                        m = child[1][inside - 1] if child else float(inside == 1)
                        mass += self.mix[s] * m
                        cdf.append(mass)
                    self.options[key] = moves, cdf
                moves, cdf = self.options[key]
                s, bits = moves[bisect(cdf, rng.random() * cdf[-1])]
                k = next((code for bit, code in forced if bit & bits), None)
                if k is None:
                    if not order:
                        return
                    # Choose the grade conditional on this shape. The
                    # likelihood ratio integrates over all remaining grades.
                    weights = self.by_size[s]
                    a, b, c = (remaining[i] * weights[i] for i in (2, 3, 4))
                    total = a + b + c
                    if not total:
                        return
                    roll = rng.random() * total
                    k = 2 if roll < a else 3 if roll < a + b else 4
                    importance *= total / (len(order) * self.mix[s])
                    remaining[k] -= 1
                    order.remove(k)
                else:
                    importance *= self.shapes[k, s] / self.mix[s]
                if not importance:
                    return
                inside -= 1
            else:
                if not order:
                    return
                k = order.pop(rng.randrange(len(order)))
                first = (free & -free).bit_length() - 1
                moves = [
                    (s, bits)
                    for s, bits in ORIGINS[first]
                    if not bits & ~free and self.shapes[k, s]
                ]
                if not moves:
                    return
                s, bits = rng.choices(
                    moves, weights=[self.shapes[k, s] for s, bits in moves]
                )[0]
            path.append((k, s, bits))
            free ^= bits
        # Tall objects may reach into later rows past the last visible
        # item. Enforce the rule at the last *sampled* cell too.
        if not packed_prefix(FULL ^ free):
            return
        return path, 120 - free.bit_count(), importance


def plan(
    layout,
    reserved,
    observed,
    closed,
    free,
    exact,
    lower,
    whole,
    feasible,
    grade_area,
    n,
    seed,
    markers=(),
):
    """Condition on counts first, then cover each interior cell exactly once."""
    from .counts import CountPrior, stratified

    d = len(closed)
    capacity = free.bit_count()
    law = CountPrior(layout, observed, exact, lower, feasible, capacity)
    buckets = {}
    shape_prob = np.zeros((5, len(SHAPES)))
    for j, g in enumerate(GRADES[d:], d):
        if exact.get(g, observed[j] + 1) <= observed[j]:
            continue
        for item in layout.pool(g):
            size = SHAPES.index(item[:2])
            shape_prob[j, size] = item[3]
            buckets[j, size] = item
        shape_prob[j] = normalize(shape_prob[j])
    mix = law.means()
    if not mix.any():
        if (
            not packed_prefix(FULL ^ free)
            or markers
            or (whole is not None and whole != len(reserved))
        ):
            raise ValueError("连续格盘与品质或件数线索冲突")
        return [reserved] * n, [1.0] * n, 0
    remaining_area = {}
    for g, total in grade_area.items():
        if g not in closed:
            shown = sum(
                o[0] * o[1] for o, pos in reserved if layout.items[o[4][0]][0] == g
            )
            remaining_area[GRADES.index(g)] = total - shown
    target = None
    if all(
        j in remaining_area or exact.get(GRADES[j]) == observed[j] for j in range(d, 5)
    ):
        target = (FULL ^ free).bit_count() + sum(remaining_area.values())
    # A marker constrains the covering object, not the origin of a 1x1.
    # An uncoloured solid outline instead fixes the entire footprint.
    required = sum(bits for bits, *_ in markers)

    @lru_cache(None)
    def allowed(s, bits):
        touched = [m for m in markers if bits & m[0]]
        if len(touched) != 1:
            return {}
        foot, g, c, solid = touched[0]
        if solid and bits != foot:
            return {}
        return {
            k: pool[0]
            for k in range(d, 5)
            if (not g or g == GRADES[k])
            and shape_prob[k, s]
            and (pool := layout.pool(GRADES[k], c, SHAPES[s]))
        }

    def compatible(s, bits):
        return not bits & required or bool(allowed(s, bits))

    cover = Completions(
        FULL ^ free,
        len(reserved),
        shape_prob,
        mix,
        capacity,
        target,
        required,
        compatible if markers else None,
    )
    minimum = cover.minimum
    total = whole - len(reserved) if whole is not None else None
    counts, prior = law.table(d, minimum, total)
    lengths = counts.sum(1)
    unique, inverse = np.unique(lengths, return_inverse=True)
    by_length = cover.distribution(unique, np.ones(len(unique)))
    prob = normalize(prior * by_length[inverse.ravel()])
    rng = Random(seed)
    paths = []
    weights = []
    # Stratified importance sampling. The defensive component increases
    # coverage of uncommon triples without assigning them extra price mass.
    indices, correction = stratified(prob, n, rng)
    forced = [(bits, GRADES.index(g)) for bits, g, c, solid in markers if g]
    for ix, ratio in zip(indices, correction):
        order = [j for j in range(d, 5) for _ in range(counts[ix, j])]
        sample = cover.sample(order, rng, forced)
        if not sample:
            continue
        moves, used, weight = sample
        if weight <= 0:
            continue
        if any(
            sum(SHAPES[s][0] * SHAPES[s][1] for k, s, _ in moves if k == j) != total
            for j, total in remaining_area.items()
        ):
            continue
        weight *= ratio / n
        chosen = reserved.copy()
        for k, s, bits in moves:
            item = buckets[k, s]
            if bits & required:
                narrowed = allowed(s, bits).get(k)
                if not narrowed:
                    weight = 0.0
                    break
                weight *= narrowed[3] / item[3]
                item = narrowed
            chosen.append((item, (bits & -bits).bit_length() - 1))
        if not weight:
            continue
        paths.append(chosen)
        weights.append(weight * layout.occupancy_weight(used))
    if not paths:
        raise SearchExhausted("没有与轮廓兼容的摆法")
    return paths, weights, minimum
