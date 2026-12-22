"""Propose packed, oriented layouts conditional on a displayed area mean.

A path consists of an exact prefix tiling, a grade sequence and catalogue IDs.
Only the price of the chosen size is integrated out here. Other observations,
including overlapping category sums, use the common price plan. The result is
an importance sampler, not an assertion that the game draws in this order.
"""

from __future__ import annotations

from valuation.work import checkpoint
from collections import defaultdict
from functools import lru_cache
from math import comb, log, prod
from random import Random

import numpy as np
from game_rules import GRADES
from grid_geometry import FULL, W, packed_prefix

from .counts import normalized, quantile_grid
from .constraints import MAX_SUM_UNITS
from .ordered import BITS as ORIGIN
from .ordered import ORIGINS
from .venue import SHAPES


class Budget(Exception):
    """Return to the general proposal without inferring impossibility."""


def pick(options, rng, total=None):
    if total is None:
        total = sum(p for _, p in options)
    if not total > 0:
        raise ArithmeticError("empty conditional distribution")
    target = rng.random() * total
    last = None
    for move, mass in options:
        if mass > 0:
            last = move
            target -= mass
            if target < 0:
                return move
    return last


@lru_cache(256)
def small_frontier(free, limit=14500):
    """Bound the number of geometric states before allocating polynomials.

    This memo keeps a boolean per mask, never price data from another venue.
    Ignoring markers is conservative for the cost estimate. A negative result
    selects a cheaper proposal, not a mathematical exclusion.
    """
    todo = [free]
    seen = {free}
    while todo:
        m = todo.pop()
        if not m:
            continue
        for _, bits in ORIGINS[(m & -m).bit_length() - 1]:
            if bits & ~m:
                continue
            child = m ^ bits
            if child not in seen:
                if len(seen) >= limit:
                    return False
                seen.add(child)
                todo.append(child)
    return True


class Prefix:
    """Enumerate footprints, never the combinatorial list of complete boards.

    Each frontier stores one mass per (number of unseen items, size histogram).
    A terminal edge is possible only if every cell up to the last occupied
    cell is covered. An observation at the start of a long row is not evidence
    that its remaining tail is occupied.
    """

    def __init__(
        self,
        layout,
        free,
        focus,
        mix,
        limit,
        *,
        anchors=None,
        required=0,
        marked_pivot=1.,
        max_nodes=14500,
        max_terms=9500000,
    ):
        self.free = free
        self.sizes = [s for s, (w, h) in enumerate(SHAPES) if w * h == focus]
        # One base-121 digit per orientation and a final item counter.
        self.stride = [
            1 + (121 ** (1 + self.sizes.index(s)) if s in self.sizes else 0)
            for s in range(len(SHAPES))
        ]
        self.nodes = {}
        self.cache = {}
        self.nterms = 0
        occ = {n: float(layout.occupancy_weight(n)) for n in range(121)}

        offsets = [
            (int(s == self.sizes[0]), int(s in self.sizes[1:]))
            for s in range(len(SHAPES))
        ]
        if len(self.sizes) > 2:
            raise Budget

        def solve(mask):
            if mask in self.nodes:
                return self.nodes[mask][1]
            if len(self.nodes) >= max_nodes:
                raise Budget
            options = []
            # Rectangular views of the generating function. Axis 0 and 1
            # count the two orientations; the last axis counts every item.
            # Shift all coefficients on an edge together. The per-mask
            # bounding box uses attainable dimensions, not total free area.
            filled = FULL ^ mask
            end = packed_prefix(filled) and not mask & required
            na = nb = width = int(end)
            if mask:
                pos = (mask & -mask).bit_length() - 1
                for s, foot in ORIGINS[pos]:
                    if foot & ~mask or mix[s] <= 0:
                        continue
                    t = anchors(s, foot) if anchors and foot & required else s
                    if t is None or not mix[t]:
                        continue
                    child = mask ^ foot
                    suffix = solve(child)
                    if suffix is None:
                        continue
                    p = (marked_pivot if t != s else 1.) if s in self.sizes else mix[t]
                    options.append((s, child, p))
                    a, b = offsets[s]
                    x, y, w = suffix.shape
                    na = max(na, x + a)
                    nb = max(nb, y + b)
                    width = max(width, w + 1)
            if not width:
                self.nodes[mask] = ((), None)
                return None
            width = min(width, limit + 1)
            self.nterms += na * nb * width
            if self.nterms > max_terms:
                raise Budget
            z = np.zeros((na, nb, width))
            if end:
                z[0, 0, 0] = occ[filled.bit_count()]
            for s, child, p in options:
                a, b = offsets[s]
                value = self.nodes[child][1]
                x, y, w = value.shape
                w = min(w, width - 1)
                if w:
                    dest = z[a : a + x, b : b + y, 1 : 1 + w]
                    if p == 1.0:
                        dest += value[:, :, :w]
                    else:
                        dest += value[:, :, :w] * p
            self.nodes[mask] = (options, z)
            return z

        try:
            z = solve(free)
            self.root = (
                {}
                if z is None
                else {
                    (j + 121 * a + 14641 * b): float(z[a, b, j])
                    for a, b, j in np.argwhere(z > 0).tolist()
                }
            )
        finally:
            solve = None

    def mass(self, mask, key):
        if key < 0:
            return 0.0
        b, rem = divmod(key, 14641)
        a, slots = divmod(rem, 121)
        v = self.nodes[mask][1]
        if v is None or a >= v.shape[0] or b >= v.shape[1] or slots >= v.shape[2]:
            return 0.0
        return float(v[a, b, slots])

    def signature(self, key):
        return tuple(
            s for j, s in enumerate(self.sizes, 1) for _ in range(key // (121**j) % 121)
        )

    def draw(self, key, rng):
        free = self.free
        path = []
        while key:
            t = (free, key)
            choices = self.cache.get(t)
            if choices is None:
                choices = [
                    (
                        (s, child),
                        p * self.mass(child, key - self.stride[s]),
                    )
                    for s, child, p in self.nodes[free][0]
                ]
                if len(self.cache) < 50000:
                    self.cache[t] = choices
            s, child = pick(choices, rng)
            path.append((s, (free & -free).bit_length() - 1))
            free = child
            key -= self.stride[s]
        assert packed_prefix(FULL ^ free)
        return path


@lru_cache(1)
def _prefix(layout, free, focus, mix, occupancy):
    """A deterministic geometry table for local refinements of the same grid.

    No draws, rewards, opponent observations or calculated prices are cached.
    Both the venue's layout instance and the complete coefficient vector are
    part of the key. The draw cache contains only transition probabilities.
    """
    try:
        return Prefix(layout, free, focus, mix, free.bit_count())
    except Budget:
        return None


def grade_totals(layout):
    # Some venue priors store weighted counts, others probabilities.
    # Choosing a grade is paid for by the count law. Shape and ID
    # probabilities must always condition on that grade.
    return tuple(sum(row[3] for row in layout.pool(g)) for g in GRADES)


class Price:
    """Convolve oriented, possibly ungraded catalogue pools before placement.

    A slot with known grade has the catalogue probabilities conditional on
    its known fields. For hidden grades use the proposal mixture times the
    within-grade shape mass. The grade mixture is corrected after sampling.
    """

    def __init__(self, scope, items, known, open_slots, domains, pi):
        self.scope = scope
        self.known = known
        self.open_slots = open_slots
        self.domains = domains
        self.pi = pi
        self.items = items
        self.norm = grade_totals(items)
        self.memory = 0
        self.entries = {}
        self.table = {(): np.ones(1)}

    def options(self, domain, fixed):
        key = (tuple(o[4] if o else () for o in domain), fixed)
        if key not in self.entries:
            options = defaultdict(float)
            for j, row in enumerate(domain):
                if not row:
                    continue
                weight = (
                    1.0 / sum(self.items.freq[code] for code in row[4])
                    if fixed
                    else self.pi[j] / self.norm[j]
                )
                if weight <= 0:
                    continue
                for code in row[4]:
                    p = self.items.items[code][4] // 50
                    options[(j, p)] += float(weight * self.items.freq[code])
            self.entries[key] = tuple((j, p, w) for (j, p), w in options.items())
        return self.entries[key]

    def extend(self, types, cap):
        t = self.table.get(types)
        if t is not None:
            return t
        if not types:
            return self.table[()]
        prev = self.extend(types[:-1], cap)
        opts = self.blocks[types[-1]]
        max_price = max((p for _, p, _ in opts), default=0)
        count = min(len(prev) + max_price, cap + 1)
        self.memory += count
        # At most 128 MiB of dense prefix coefficients per active solve.
        if self.memory > 128 * 1024 * 1024 // 8:
            raise Budget
        t = np.zeros(count)
        # Keep both the output window and the multiply buffer hot. Avoid
        # allocating a multi-MB temporary for every catalogue price on Windows.
        block = min(count, 32768)
        scratch = np.empty(block)
        for start in range(0, count, block):
            checkpoint()
            stop = min(start + block, count)
            for _, price, pr in opts:
                lo = max(start, price)
                hi = min(stop, price + len(prev))
                if hi > lo:
                    tmp = scratch[:hi-lo]
                    np.multiply(prev[lo-price:hi-price], pr, out=tmp)
                    t[lo:hi] += tmp
        self.table[types] = t
        return t

    def coefficient(self, types, s, cap):
        """Only one final sum is queried. Intern shared prefixes, not leaves."""
        if not types:
            return float(s == 0)
        saved = self.table.get(types)
        if saved is not None:
            return float(saved[s]) if 0 <= s < len(saved) else 0.0
        prev = self.extend(types[:-1], cap)
        return sum(
            pr * float(prev[s - p])
            for _, p, pr in self.blocks[types[-1]]
            if 0 <= s - p < len(prev)
        )

    def prepare(self, signatures):
        entries = list(self.known) + list(self.open_slots) + list(self.domains)
        self.blocks = [
            self.options(d, i < len(self.known)) if d is not None else ()
            for i, d in enumerate(entries)
        ]
        self.data = {}
        base = len(self.known) + len(self.open_slots)
        goals = {sig: self.scope.goal(base + len(sig)) for sig in signatures}
        cap = max((s for s in goals.values() if s is not None), default=0)
        self.cap = cap
        if cap > MAX_SUM_UNITS:
            raise Budget
        for sig, s in goals.items():
            if s is None:
                continue
            spec = tuple(range(base)) + tuple(base + x for x in sig)
            p = self.coefficient(spec, s, cap)
            if p > 0:
                self.data[sig] = (spec, s, p)

    def restrict(self, raw, sig):
        if sig not in self.data:
            base = len(self.known) + len(self.open_slots)
            spec = tuple(range(base)) + tuple(base + x for x in sig)
            s = self.data[raw][1]
            self.data[sig] = (spec, s, self.coefficient(spec, s, self.cap))
        return self.data[sig][2] / self.data[raw][2]

    def draw_many(self, draws, rows):
        """Group by identical price signature, preserving the scalar RNG order.

        Each column is one catalogue entry, each row a different residual.
        Use only positive coefficient lookups. Empty and oversized prefixes
        are never rounded to an available price.
        """
        for types, tasks in draws.items():
            remaining = len(types) - len(self.known)
            if remaining <= 0:
                continue
            # At most 256 physical paths by the catalogue width.
            for start in range(0, len(tasks), 256):
                checkpoint()
                chunk = tasks[start : start + 256]
                coins = np.array([s for _, s, _ in chunk], int)
                u = np.array([v for _, _, v in chunk])
                result = np.empty((len(chunk), remaining), int)
                for j in range(remaining):
                    i = len(types) - j - 1
                    prev = self.table[types[:i]]
                    grades, cost, pr = zip(*self.blocks[types[i]])
                    delta = coins[:, None] - cost
                    valid = (delta >= 0) & (delta < len(prev))
                    cdf = (prev[delta.clip(0, len(prev) - 1)] * pr * valid).cumsum(1)
                    if (cdf[:, -1] <= 0).any():
                        raise ArithmeticError("empty conditional distribution")
                    target = u[:, j] * cdf[:, -1]
                    target = np.minimum(target, np.nextafter(cdf[:, -1], 0.0))
                    index = (cdf <= target[:, None]).sum(1)
                    result[:, remaining - j - 1] = np.asarray(grades)[index]
                    coins -= np.asarray(cost)[index]
                for (idx, _, _), pivots in zip(chunk, result.tolist()):
                    rows[idx][1].extend(pivots)

    def draw(self, sig, rng):
        types, s, _ = self.data[sig]
        grades = []
        while len(types) > len(self.known):
            prev = self.table[types[:-1]]
            choices = [
                ((j, p), pr * float(prev[s - p]))
                for j, p, pr in self.blocks[types[-1]]
                if 0 <= s - p < len(prev) and prev[s - p] > 0
            ]
            j, p = pick(choices, rng)
            grades.append(j)
            s -= p
            types = types[:-1]
        return grades[::-1]


def tilted(a, count):
    if not count:
        return a
    index = np.arange(a.shape[1], dtype=float)
    factor = np.ones_like(index)
    for k in range(count):
        factor *= np.maximum(0, index - k)
    return a * factor


class Joined:
    """Evaluate only requested coefficients of (CB) * (A(SZ)).

    Many different five-grade vectors share a left or right polynomial.
    Cache each half independently. Full backward paths through BASZ are
    only needed for the sampled historical rows, not for every centre.
    All sums are of nonnegative terms, including thin-tail coefficients.
    """

    def __init__(self, law, limit):
        self.axes = law.axes
        self.limit = limit + 1
        # This cache is local to one draw, not shared between venues.
        self.memo = {}
        size = len(law.mass) * self.limit * 8
        self.max_entries = max(2, min(192, (32 * 1024**2) // size))
        # Distinct historical boxes can use exactly the same S/Z kernels.
        # Byte-equality is conservative: a merely similar pair isn't shared.
        self.equivalent = {}
        for tag, axes in ((0, self.axes[:2]), (2, self.axes[2:]), (3, self.axes[3:])):
            groups = {}
            source = []
            index = []
            for r, values in enumerate(zip(*axes)):
                key = tuple(a[: self.limit].tobytes() for a in values)
                if key not in groups:
                    groups[key] = len(source)
                    source.append(r)
                index.append(groups[key])
            self.equivalent[tag] = source, index

    def pair(self, key, x, y):
        hit = self.memo.get(key)
        if hit is None:
            source, index = self.equivalent[key[0]]
            hit = np.array([np.convolve(x[r], y[r])[: self.limit] for r in source])[
                index
            ]
            if len(self.memo) >= self.max_entries:
                self.memo.pop(next(iter(self.memo)))
            self.memo[key] = hit
        return hit

    def split(self, d, lengths):
        axes = [tilted(a[:, : self.limit], n) for a, n in zip(self.axes, d)]
        cb = self.pair((0, *d[:2]), *axes[:2])
        sz = self.pair((3, *d[3:]), *axes[3:])
        right = self.pair((2, *d[2:]), axes[2], sz)
        unique, rev = np.unique(lengths, return_inverse=True)
        joint = np.empty((len(cb), len(unique)))
        for col, k in enumerate(unique):
            lo, hi = max(0, k + 1 - right.shape[1]), min(k + 1, cb.shape[1])
            joint[:, col] = np.einsum(
                "ij,ij->i", cb[:, lo:hi], right[:, k + 1 - hi : k + 1 - lo][:, ::-1]
            )
        return axes, (right, sz, axes[4]), joint[:, rev.ravel()]

    def selected(self, axes, suffix, rows):
        unique, take = np.unique(rows, return_inverse=True)
        first = np.array(
            [np.convolve(axes[1][r], suffix[0][r])[: self.limit] for r in unique]
        )
        return (first[take.ravel()], *(a[rows] for a in suffix))


class Grades:
    """Condition the existing venue count law on a few ordered grade draws.

    For count vector c and required pivot counts d the probability of one
    particular ordered list of grades is prod((c_j)_{d_j}) / (sum c)_{sum d}.
    Multiplying each count kernel by its falling factorial retains the shared
    mixture centre. No list of historically observed complete boxes is used.
    """

    def __init__(self, law):
        self.law = law
        self.cache = {}
        self.base = self.tilt((0,) * 5)[-1].sum(axis=0)

    def tilt(self, d):
        # A count vector changes only its suffixes. Convolve them once.
        # Eviction costs recomputation; a large number of distinct price
        # signatures must never cause a different proposal to take over.
        size = self.law.capacity + 1
        suffix = [np.ones((len(self.law.mass), 1))]
        axes = []
        for j in range(4, -1, -1):
            key = d[j:]
            found = self.cache.get(key)
            if found is None:
                a = tilted(self.law.axes[j], d[j])
                term = np.array(
                    [np.convolve(x, y)[:size] for x, y in zip(a, suffix[-1])]
                )
                if len(self.cache) >= 144:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[key] = (a, term)
            else:
                a, term = found
            axes.append(a)
            suffix.append(term)
        return axes[::-1] + suffix

    def draw(self, rows, rng):
        groups = defaultdict(list)
        for i, (length, pivots) in enumerate(rows):
            groups[tuple(pivots.count(j) for j in range(5))].append(i)
        counts = np.zeros((len(rows), 5), int)
        weights = np.zeros(len(rows))
        join = (
            Joined(self.law, max(r[0] for r in rows))
            if len(groups) > 1 and len(self.law.mass) * len(groups) >= 192
            else None
        )
        for d, idx in groups.items():
            lengths = np.array([rows[i][0] for i in idx])
            if join:
                axes, suffix, joint = join.split(d, lengths)
            else:
                stack = self.tilt(d)
                axes = stack[:5]
                joint = stack[-1][:, lengths]
            mass = joint.sum(axis=0)
            ok = mass > 0
            if not ok.any():
                continue
            left = lengths[ok].copy()
            chosen = np.asarray(idx)[ok]
            denom = self.base[left].copy()
            for j in range(sum(d)):
                denom *= left - j
            weights[chosen] = mass[ok] / denom
            order = getattr(self.law, "order", None)
            block = joint[:, ok]
            if order is None:
                u = rng.random((5, len(left)))
            else:
                block = block[order]
                u = np.empty((5, len(left)))
                for length in np.unique(left):
                    mask = left == length
                    u[:, mask] = quantile_grid(rng, (5, int(mask.sum())))
            cdf = block.cumsum(0)
            row = (cdf <= u[0] * (mass[ok] if order is None else cdf[-1])).sum(0).clip(0, len(joint) - 1)
            if order is not None:
                row = order[row]
            if join:
                selected = join.selected(axes, suffix, row)
            for k, a in enumerate(axes[:4]):
                prev = selected[k] if join else stack[-2 - k][row]
                cols = np.arange(min(a.shape[1], left.max() + 1))
                y = left[:, None] - cols
                prob = (
                    a[row[:, None], cols]
                    * np.take_along_axis(prev, y.clip(0, prev.shape[1] - 1), axis=1)
                    * ((y >= 0) & (y < prev.shape[1]))
                )
                cdf = prob.cumsum(1)
                if (cdf[:, -1] <= 0).any():
                    raise Budget
                counts[chosen, k] = (cdf <= cdf[:, [-1]] * u[k + 1, :, None]).sum(1)
                left -= counts[chosen, k]
            counts[chosen, 4] = left
            counts[chosen] -= np.asarray(d)
        return counts, weights


def sparse_mean(scope):
    """A single item cannot yield this displayed mean on the price lattice."""
    return scope.goal(1) is None


def stratify_counts(choices, proposal, n):
    """Allocate one systematic draw per feasible denominator when possible.

    Keep the original relative probabilities within a count. The importance
    ratio below compensates for this proposal, including its guaranteed part.
    """
    groups = defaultdict(list)
    for i, (_, sig, _, _) in enumerate(choices):
        groups[len(sig)].append(i)
    if len(groups) < 2 or n < len(groups):
        return proposal
    # The systematic sample needs each count's interval to be contiguous.
    order = [i for group in groups.values() for i in group]
    choices[:] = [choices[i] for i in order]
    p = proposal[order]
    quota = np.empty_like(p)
    offset = 0
    for group in groups.values():
        end = offset + len(group)
        quota[offset:end] = normalized(p[offset:end])
        offset = end
    return normalized((n-len(groups))*p + quota)


def propose(
    layout,
    scope,
    law,
    reserved,
    need,
    free,
    minimum,
    total,
    n,
    seed,
    proposal,
    others=(),
    grade_area=None,
    *, empty_sizes=(),
):
    """Return (paths, weights) with the displayed size likelihood paid once."""
    # A category point occupies some cell of one item; its length and
    # origin are latent. Place it back into the free mask, then require the
    # covering footprint to use that category's restricted catalogue.
    markers = {1 << (x + W * y): (q, cat) for q, cat, x, y, wh in need if not wh}
    need = [r for r in need if r[-1]]
    required = sum(markers)
    free |= required
    focus = scope.number
    size = free.bit_count()
    # Bound resources by actual frontier complexity; sparse earlier states can
    # otherwise accumulate a large intermediate polynomial.
    if not any(np.any(a[:, 1:]) for a in law.axes):
        raise Budget
    wide = size > 84 or size // focus > 22 or (size > 25 and not small_frontier(free))
    grades = Grades(law)
    mu = law.means()
    ok = np.array([np.any(a[:, 1:] > 0) for a in law.axes])
    pi = normalized(np.where(ok, mu + 0.1, 0.0))
    pi = pi.tolist()
    rng = Random(seed + 434991)
    ns = np.random.default_rng(seed + 998837)

    def domain(wh, category=None, grade=None):
        return tuple(
            rows[0]
            if (not grade or grade == g) and (rows := layout.pool(g, category, wh))
            else None
            for g in GRADES
        )

    domains = [domain(wh) for wh in SHAPES]
    categories = {
        cat: i + 1 for i, cat in enumerate(sorted(set(markers.values()), key=str))
    }
    for q, cat in categories:
        domains.extend(domain(wh, cat, q) for wh in SHAPES)

    def label(s, foot):
        visible = foot & required
        if not visible:
            return s
        if visible not in markers:
            return None
        return s + len(SHAPES) * categories[markers[visible]]

    norm = grade_totals(layout)
    mix = [
        sum(p * opt[3] / scale for p, opt, scale in zip(pi, d, norm) if opt)
        for d in domains
    ]
    # A zero mean for a size rules out every orientation of that size.
    # Eliminate it before packing, including marker-specific domains. Keep
    # the original catalogue normalizers and the final likelihood check.
    if empty_sizes:
        for j in range(len(mix)):
            w, h = SHAPES[j % len(SHAPES)]
            if w*h in empty_sizes:
                mix[j] = 0.
    prefix = None
    # Only like-for-like size-mean proposals share a partition estimate.
    # Coupled pivot solvers have their own selection probabilities.
    comparable = not others and scope.mean and sum(
        scope.goal(k) is not None for k in range(1, 120 // focus + 1)
    ) > 1
    # The prefix integrates pivot prices before it knows which markers
    # they cover. Discount the unrestricted pivot on marked cells during
    # proposal only. Restore the exact likelihood when the cells are known.
    marked_pivot = .03 if others and required and not grade_area else 1.
    # Check all denominators on tractable single-cell boards, even when
    # the same fractional mean can arise from very different item counts.
    sparse = comparable and sparse_mean(scope)
    enumerate_counts = sparse or (getattr(layout, "count_strata", False) and getattr(layout, "wide", False))
    if not wide or (enumerate_counts and focus == 1 and small_frontier(free)):
        try:
            prefix = (
                Prefix(layout, free, focus, mix, size, anchors=label, required=required, marked_pivot=marked_pivot)
                if required
                else _prefix(layout, free, focus, tuple(mix), tuple(layout.occupancy))
            )
        except Budget:
            pass
    known = []
    for row, pos in reserved:
        if row[0] * row[1] == focus:
            j = GRADES.index(layout.items[row[4][0]][0])
            known.append(tuple(row if k == j else None for k in range(5)))
    open_slots = []
    ordinary = []
    for _, cat, x, y, wh in need:
        d = domain(wh, cat)
        if wh[0] * wh[1] == focus:
            open_slots.append((d, x + W * y))
        else:
            ordinary.append((d, x + W * y, 1.0))
    price = Price(scope, layout, known, [d for d, _ in open_slots], domains, pi)
    known_count = len(reserved) + len(need)
    deferred = False
    if prefix is None:
        marked_pivot = 1.
        from .price_guide import Particles

        orientations = [s for s, (w, h) in enumerate(SHAPES) if w * h == focus]
        # First bound the work of the count guide. An expensive pair uses
        # the denominator-only guide and the common exact residual solver.
        pairs = len(orientations) > 1
        width = sum(len(row[4]) for s in orientations for row in domains[s] if row)
        deferred = pairs and width * (size // focus) > 1024
        # A rare signed amount can concentrate a whole population on a
        # handful of paths. Generate extra cheap paths, expand only n.
        proposals = max(n, min(10 * n, 2240)) if pairs and not deferred else n
        prefix = Particles(
            layout,
            free,
            mix,
            required,
            label,
            price,
            sum(mu) - len(need),
            known_count,
            proposals,
            rng,
            deferred=deferred,
        )
    signatures = {prefix.signature(key) for key in prefix.root}
    if deferred:
        ordinary.extend((d, pos, 1.0) for d, pos in open_slots)
    else:
        price.prepare(signatures)
    choices = []
    for key, mass in sorted(prefix.root.items()):
        k = key % 121
        L = k + len(need)
        if L < minimum or total is not None and L != total:
            continue
        sig = prefix.signature(key)
        if L >= len(grades.base) or not grades.base[L]:
            continue
        if deferred:
            if scope.goal(len(known) + len(open_slots) + len(sig)) is None:
                continue
        elif sig not in price.data:
            continue
        # The visible rectangles occupy particular ranks in an ordered
        # sequence; count the corresponding placement evidence only once.
        mass *= (
            grades.base[L]
            * (1.0 if deferred else price.data[sig][2])
            / comb(known_count + k, k)
        )
        if mass > 0:
            choices.append((key, sig, L, mass))
    if not choices:
        raise Budget
    prob = normalized(np.array([c[-1] for c in choices]))
    proposal_prob = normalized(np.sqrt(prob))
    axes = {}
    if grade_area:
        from .neutral import partition, reachability

        for g, goal in grade_area.items():
            j = GRADES.index(g)
            axes[j] = int(goal) - sum(
                row[0] * row[1]
                for row, _ in reserved
                if layout.items[row[4][0]][0] == g
            )
    if others and not deferred and not axes:
        from .coupled import prepare

        return prepare(
            layout,
            prefix,
            choices,
            prob,
            proposal_prob,
            grades,
            pi,
            reserved,
            need,
            scope,
            others,
            domains,
            rng,
            n,
            proposal,
            (label, price, marked_pivot) if required else None,
        )
    stratified = False
    if comparable:
        selected = stratify_counts(choices, proposal_prob, n)
        if selected is not proposal_prob:
            stratified = True
            proposal_prob = selected
            prob = normalized(np.array([c[-1] for c in choices]))
    cdf = proposal_prob.cumsum()
    cdf[-1] = 1.0
    indices = np.searchsorted(cdf, (np.arange(n) + rng.random()) / n, side="right")
    rows = []
    marked = {}
    draws = defaultdict(list)
    for index, i in enumerate(indices):
        if not index % 32: checkpoint()
        key, sig, L, _ = choices[i]
        if required:
            # Collapse marker labels only in the geometry table. For the
            # sampled path restore the label-specific price polynomial and
            # weight by its mass relative to the collapsed proposal.
            path = prefix.draw(key, rng)
            actual = []
            for s, pos in path:
                code = label(s, ORIGIN[s] << pos)
                actual.append((s, code, pos))
            focused = tuple(
                sorted(code for s, code, pos in actual if s in prefix.sizes)
            )
            factor = 1.0 if deferred else price.restrict(sig, focused)
            marked[index] = actual, focused, factor
            if factor:
                sig = focused
        if deferred or (focus != 1 and len(indices) < 1000):
            rows.append((L, [] if deferred else price.draw(sig, rng)))
        else:
            types, s, _ = price.data[sig]
            u = [rng.random() for _ in range(len(types) - len(known))]
            draws[types].append((index, s, u))
            rows.append((L, []))
    price.draw_many(draws, rows)
    counts, ratios = grades.draw(rows, ns)
    # Each shape has at most five possible grades. Bind invariant
    # catalogue weights once per solve, including marker-specific domains.
    rank = {}
    terms_by_domain = {}
    if not axes:
        for d in (*domains, *(slot[0] for slot in ordinary)):
            valid = [(j, item[3], norm[j]) for j, item in enumerate(d) if item]
            rank[id(d)] = len(valid)
            terms_by_domain[id(d)] = valid
    paths = []
    weights = []
    for index, (i, (_, pivots), rem, ratio) in enumerate(
        zip(indices, rows, counts.tolist(), ratios.tolist())
    ):
        if not ratio:
            continue
        key, sig, L, _ = choices[i]
        weight = ratio * prob[i] / proposal_prob[i] / prod(pi[j] for j in pivots)
        path = reserved.copy()
        rest = ordinary.copy()
        grouped = defaultdict(list)
        if required:
            moves, sig, factor = marked[index]
            if not factor:
                continue
            weight *= factor
        else:
            moves = ((s, s, pos) for s, pos in prefix.draw(key, rng))
        for s, code, pos in moves:
            if s in prefix.sizes and not deferred:
                grouped[code].append(pos)
            else:
                rest.append((domains[code], pos, mix[code]))
        for j, (d, pos) in zip(pivots, open_slots):
            path.append((d[j], pos))
        for j, s in zip(
            pivots[len(open_slots) :], () if deferred else sig, strict=True
        ):
            path.append((domains[s][j], grouped[s].pop()))
        # Condition the remaining random permutation on admissible shapes,
        # most restrictive first, and retain the likelihood correction.
        if axes:
            needs = {j: s - pivots.count(j) * focus for j, s in axes.items()}
            if min(needs.values()) < 0:
                continue
            pending = []
            for d, pos, base in rest:
                checkpoint()
                options = tuple(
                    (j, item, item[3] / norm[j])
                    for j, item in enumerate(d)
                    if item and rem[j]
                )
                if not options:
                    break
                shape = options[0][1]
                pending.append((options, pos, base, shape[0] * shape[1]))
            else:
                pending.sort(key=lambda r: (len(r[0]), -r[3]))
                reach = reachability(pending, needs)
                weight = partition(pending, reach, needs, rem, path, weight, rng)
                if weight:
                    paths.append(path)
                    weights.append(weight)
            continue
        rest.sort(key=lambda el: rank[id(el[0])])
        slots = sum(rem)
        for d, pos, base in rest:
            terms = [
                (j, rem[j] * scale / total_mass)
                for j, scale, total_mass in terms_by_domain[id(d)]
                if rem[j]
            ]
            if not terms:
                break
            mass = sum(p for _, p in terms)
            j = pick(terms, rng, mass)
            weight *= mass / (slots * base)
            slots -= 1
            rem[j] -= 1
            path.append((d[j], pos))
        else:
            assert not any(rem)
            paths.append(path)
            if not 0 < weight < float("inf"):
                raise Budget
            weights.append(weight)
    if not paths:
        raise Budget
    if comparable:
        # The number of proposed paths, not the number surviving rejection,
        # is the denominator. Price replicas are accounted for in Bank.
        proposal["logPartition"] = (
            getattr(prefix, "log_scale", 0.) + log(sum(c[-1] for c in choices)) - log(n)
        )
    proposal.update(
        ordered=True,
        prepaid=None if deferred else scope,
        sizeGuide={
            "area": focus,
            "stratified": stratified,
            "sampler": "smc" if hasattr(prefix, "rounds") else "dp",
            "resamples": getattr(prefix, "rounds", 0),
            "drawnShapes": getattr(prefix, "npaths", None),
            "counts": sorted(
                {len(known) + len(open_slots) + len(x[1]) for x in choices}
            ),
            "states": len(prefix.nodes),
            "terms": prefix.nterms,
            "paths": len(paths),
        },
    )
    return paths, weights
