"""Importance-weighted ordered tilings for an open observation.

The compact DP in conditioned.Prefix is exact. For wider frontiers, sample
weighted paths from the same measure, preserving both grade and price support.
No object may cross a known outline, leave an interior hole, or treat a
single-cell marker as the whole footprint.
"""

from __future__ import annotations

from valuation.work import checkpoint
from bisect import bisect_right
from collections import defaultdict
from math import comb, log
from functools import lru_cache

import numpy as np
from grid_geometry import FULL

from .conditioned import Budget, Prefix
from .ordered import ORIGINS
from .constraints import MAX_SUM_UNITS
from .venue import SHAPES


def pivot_likelihood(price, orientations, max_count, count, shape):
    # Marginalize both orientations in the count guide. Their actual
    # contributions are separated again when an origin is sampled.
    nbase = len(price.known) + len(price.open_slots)
    goals = [price.scope.goal(nbase + j) for j in range(max_count + 1)]
    cap = max((s for s in goals if s is not None), default=0)
    if cap > MAX_SUM_UNITS:
        raise Budget
    fixed = [
        price.options(d, k < len(price.known))
        for k, d in enumerate(price.known + price.open_slots)
    ]
    prob = defaultdict(float)
    for s in orientations:
        for _, p, v in price.options(price.domains[s], False):
            prob[p] += v
    move = tuple((0, p, v) for p, v in prob.items())
    # A rolling polynomial bounds guide memory independently of orientation counts.
    row = np.ones(1)

    def product(row, opts):
        size = min(cap + 1, len(row) + max((p for _, p, v in opts), default=0))
        other = np.zeros(size)
        from .kernels import polynomial
        if polynomial(other,row,1,[(p,v) for _,p,v in opts],0,1):
            return other
        for _, p, v in opts:
            limit = min(size - p, len(row))
            if limit > 0:
                other[p : p + limit] += v * row[:limit]
        return other

    for opts in fixed:
        row = product(row, opts)
    weights = []
    for j, s in enumerate(goals):
        if j:
            row = product(row, move)
        weights.append(
            comb(count, j) * (1 - shape) ** (count - j) * float(row[s])
            if s is not None and s < len(row)
            else 0
        )
    return weights


class Particles:
    signature = Prefix.signature

    def __init__(
        self,
        layout,
        free,
        mix,
        required,
        label,
        price,
        expected,
        visible,
        n,
        rng,
        *,
        deferred=False,
        compact=False,
    ):
        # A price on a latent quality, rather than a shape, uses the
        # neutral ordered proposal. No artificial size price or count.
        area = price.scope.number if price is not None else None
        sizes = self.sizes = [j for j, (x, y) in enumerate(SHAPES) if x * y == area]
        if (price is not None and not sizes) or len(sizes) > 2:
            raise Budget
        focused = sizes[0] if sizes else -1
        shape = sum(mix[j] for j in sizes)
        if price is not None and not shape:
            raise Budget
        pivot = set(sizes)
        # Tilt the reference proposal towards possible counts. Every positive
        # branch remains reachable. Actual amounts are enforced by the common
        # oriented price plan, including overlaps with categories.
        count = max(1, round(expected))
        max_count = min(free.bit_count() // area, count) if area else 0
        if price is None:
            weights = []
        elif not deferred and len(sizes) > 1:
            weights = pivot_likelihood(price, sizes, max_count, count, shape)
        elif not deferred:
            sigs = [(focused,) * j for j in range(max_count + 1)]
            price.prepare(sigs)
            weights = [
                comb(count, j)
                * (1.0 - shape) ** (count - j)
                * price.data.get(sig, (0, 0, 0.0))[-1]
                for j, sig in enumerate(sigs)
            ]
        else:
            offset = len(price.known) + len(price.open_slots)
            weights = [
                comb(count, j) * (1.0 - shape) ** (count - j) * shape**j
                if price.scope.goal(offset + j) is not None
                else 0.0
                for j in range(max_count + 1)
            ]
        if sum(weights) and shape and shape < 1.0:
            target = sum(i * v for i, v in enumerate(weights)) / sum(weights)
            frac = (target + shape) / (count + 1)
            focus_tilt = (frac / (1 - frac)) / (shape / (1 - shape))
        else:
            focus_tilt = 1.0
        # First derivative of log(1/C(k+visible,k)), at the expected k.
        tilt = (count + 1) / (count + visible + 1)
        heights = [w * h for w, h in SHAPES]
        rate = [
            x * tilt * (focus_tilt if j in pivot else 1.0)
            for j, x in enumerate(mix[: len(SHAPES)])
        ]
        lo, hi = 0.0, max(2.0, sum(rate) + 1.0)
        for _ in range(38):
            mid = (lo + hi) * 0.5
            if sum(q / mid**s for q, s in zip(rate, heights)) > 1:
                lo = mid
            else:
                hi = mid
        scale = hi
        transitions = [
            x
            * tilt
            * (focus_tilt if j % len(SHAPES) in pivot else 1.0)
            / scale ** heights[j % len(SHAPES)]
            for j, x in enumerate(mix)
        ]
        tail, mass = [], 0.0
        low = ((FULL ^ free) | required).bit_length()
        for used in range(low, 121):
            mask = free & ((1 << used) - 1)
            mass += float(layout.occupancy_weight(used)) * scale ** mask.bit_count()
            tail.append((mass, mask))
        if not mass:
            raise Budget

        # Reuse the probability of the exact short suffix. Above that
        # frontier the transfer proposal is local and corrected on each
        # transition. There is no search cut on the size of the item.
        # The terminal probability is a scalar. Keep it independently
        # of the much larger tables of outgoing moves. Exhausting the
        # latter used to turn every 12-cell lookahead into a new DFS.
        @lru_cache(120)
        def moves(pos):
            # Shape labels depend on the fixed marks, not the remaining space.
            result = []
            for s, bits in ORIGINS[pos]:
                if bits & ~free:
                    continue
                code = label(s, bits)
                if code is not None and mix[code]:
                    unit = 1.0 / mix[code] if s in pivot and not deferred else 1.0
                    result.append((s, bits, transitions[code], unit))
            return result

        @lru_cache(65536)
        def suffix(m):
            if not m:
                return 1.0
            pos = (m & -m).bit_length() - 1
            z = 0.0
            for _, bits, transition, _ in moves(pos):
                if bits & m == bits:
                    z += transition * suffix(m ^ bits)
            return z

        cache = {}

        def edges(m):
            old = cache.get(m)
            if old is not None:
                return old
            pos = (m & -m).bit_length() - 1
            parts = []
            z = 0.0
            for s, bits, transition, unit in moves(pos):
                if bits & m != bits:
                    continue
                child = m ^ bits
                look = suffix(child) if child.bit_count() <= 12 else 1.0
                if not look:
                    continue
                q = transition * look
                z += q
                parts.append((z, child, s, pos, unit / look))
            if len(cache) < 16384:
                cache[m] = (z, parts)
            return z, parts

        root = self.root = defaultdict(float)
        bins = self.paths = defaultdict(list)
        # Keep all weighted particles in a common spatial band. Resample
        # when a few legal paths dominate. A prefix that finishes early
        # remains present as an absorbing state.
        population = []
        for j in range(n):
            u = mass * (j + rng.random()) / n
            m = next(mask for p, mask in tail if u <= p)
            population.append((m, (), 1.0, 0, 1.0))
        from .particle_layout import generate

        native = generate(population, rng, label, mix, transitions, pivot, deferred, shape,
                          compact and price is None)
        if native is not None:
            population, resets, nodes, normalizer = native
        else:
            normalizer = 1.0
            resets = 0
            for stop in range(24, 121, 24):
                updated = []
                wsum = sq = 0.0
                for m, seq, weight, k, factor in population:
                    checkpoint()
                    path = list(seq)
                    while m and (m & -m).bit_length() <= stop:
                        z, parts = edges(m)
                        if not parts:
                            weight = 0.0
                            break
                        u = rng.random() * z
                        for end, m, s, pos, unit in parts:
                            if u < end:
                                break
                        path.append((s, pos))
                        weight *= z * unit
                        if s in pivot:
                            k += 1
                            if not deferred:
                                weight *= shape
                                factor /= shape
                    if weight:
                        updated.append((m, tuple(path), weight, k, factor))
                        wsum += weight
                        sq += weight * weight
                if not wsum:
                    raise Budget
                if stop < 120 and wsum * wsum < 0.55 * n * sq:
                    normalizer *= wsum / n
                    resets += 1
                    population = []
                    u = rng.random() * wsum / n
                    prev = 0.0
                    for m, path, w, k, ratio in updated:
                        prev += w
                        while u < prev and len(population) < n:
                            population.append((m, path, 1.0, k, ratio))
                            u += wsum / n
                    if len(population) != n:
                        raise Budget
                else:
                    population = updated
            nodes = len(cache)
        for m, path, weight, k, factor in population:
            assert not m
            length = len(path) // 2 if isinstance(path, bytes) else len(path)
            weight *= factor / (tilt ** length * focus_tilt**k)
            key = (
                length
                + 121 * k
                + (14520 * sum(s != focused and s in pivot for s, _ in path) if k and len(pivot)>1 else 0)
            )
            root[key] += weight
            bins[key].append((root[key], path))
        # The end-mask proposal and all particle resets divide out constants.
        # Retain them for comparisons with other runs of this same request.
        if not normalizer > 0 or not np.isfinite(normalizer):
            raise Budget
        self.log_scale = log(mass) + log(normalizer) - log(n)
        self.rounds = resets
        self.npaths = len({p for a in bins.values() for w, p in a})
        self.nodes = range(nodes)
        self.nterms = n
        cache.clear()
        suffix.cache_clear()
        suffix = None
        if not root:
            raise Budget
        if price is not None:
            price.table = {(): price.table[()]}
            price.memory = 0

    def draw(self, key, rng):
        a = self.paths[key]
        i = bisect_right(a, rng.random() * self.root[key], key=lambda x: x[0])
        return a[min(i, len(a) - 1)][1]
