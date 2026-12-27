"""Eliminate a second size mean *after* crossing category subtotals.

Layouts contain marked grade/shape observations, not a completed quality list.
All other IDs are proposed from a grade mixture. Only once the price constraints
have been reconciled is the proposal corrected to the joint count law. Thus the
same hidden catalogue item can take part in several observations at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma
from types import SimpleNamespace

import numpy as np
from game_rules import CATS, GRADES

from .conditioned import Budget, grade_totals
from .constraints import Limit, Slots, draw
from .venue import SHAPES
from .ordered import BITS
from .work import checkpoint

LOG_FACTORIAL = np.array([lgamma(c + 1) for c in range(121)])


@dataclass(frozen=True)
class Pilot:
    law: object
    mass: np.ndarray
    freq: np.ndarray
    pi: tuple
    known: frozenset
    quality: bool = False

    def correction(self, bank):
        """Ratio of mixture probability to the iid grade law for one sequence."""
        c = bank.n.astype(int) - self.law.observed[:, None]
        length = c.sum(0)
        valid = (c.min(0) >= 0) & (length >= 0) & (length < len(self.mass))
        factors = np.zeros(len(length))
        if not valid.any():
            return factors
        # Integrate across the same historical centres as CountPrior.
        counts, rev = np.unique(c[:, valid].T, axis=0, return_inverse=True)
        product = np.ones((len(self.law.mass), len(counts)))
        logp = np.zeros(len(counts))
        for j, a in enumerate(self.law.axes):
            n = counts[:, j]
            product *= a[:, n]
            if not self.pi[j] and n.any():
                product[:, n > 0] = 0
            elif self.pi[j] > 0:
                logp += n * np.log(self.pi[j])
        length = counts.sum(1)
        logp += LOG_FACTORIAL[length] - LOG_FACTORIAL[counts].sum(1)
        target = product.sum(0)
        possible = (target > 0) & (self.mass[length] > 0)
        target[possible] = np.exp(
            np.log(target[possible])
            - np.log(self.mass[length[possible]])
            - logp[possible]
        )
        target[~possible] = 0
        if not np.isfinite(target).all():
            raise Limit
        factors[valid] = target[rev]
        return factors


def prepare(
    layout,
    prefix,
    choices,
    prob,
    proposal_prob,
    grades,
    pi,
    reserved,
    need,
    focus,
    others,
    domains,
    rng,
    n,
    proposal,
    marked=None,
):
    """Intersect all size denominator lattices before spending any ID draws."""
    # Each path has the primary size likelihood integrated by Price, and
    # simple orientation weights for every other cell. Restore each
    # point label on the enclosing footprint before drawing catalogue IDs.
    known = frozenset(pos for row, pos in reserved)
    norm = grade_totals(layout)
    factor = [(a or 1.0) / b for a, b in zip(pi, norm)]
    freq = np.array(
        [
            float(f) * factor[GRADES.index(g)]
            for f, (g, *_) in zip(layout.freq, layout.items)
        ]
    )
    pilot = Pilot(grades.law, grades.base, freq, tuple(pi), known)

    def merge(d):
        codes = tuple(
            code for j, row in enumerate(d) if row and pi[j] for code in row[4]
        )
        if codes:
            return (None, None, None, None, codes)

    pools = [merge(d) for d in domains]
    fixed = reserved.copy()
    for _, cat, x, y, wh in need:
        row = merge(
            [rows[0] if (rows := layout.pool(g, cat, wh)) else None for g in GRADES]
        )
        if not row:
            raise Budget
        fixed.append((row, x + 12 * y))
    base = [layout.items[row[4][0]][2] * layout.items[row[4][0]][3] for row, _ in fixed]
    checks = [
        (
            base.count(sc.number),
            frozenset(j for j, (w, h) in enumerate(SHAPES) if w * h == sc.number),
            frozenset(k for k in range(120 // sc.number + 1) if sc.goal(k) is not None),
        )
        for sc in others
    ]
    count = max(n, min(3 * n, 1920))
    if marked and marked[2] != 1.:
        count = max(count, min(12*n, 12288))
    cdf = proposal_prob.cumsum()
    cdf[-1] = 1.0
    hits = np.searchsorted(cdf, (np.arange(count) + rng.random()) / count, side="right")
    candidates = []
    for step, i in enumerate(hits.tolist()):
        if step % 64 == 0:
            checkpoint()
        shape = prefix.draw(choices[i][0], rng)
        if all(
            off + sum(s in types for s, _ in shape) in possible
            for off, types, possible in checks
        ):
            factor = 1.
            if marked:
                label, price, tilt = marked
                coded = [(label(s, BITS[s] << pos), pos) for s, pos in shape]
                if any(code is None for code, _ in coded):
                    continue
                focused = tuple(sorted(code for code, _ in coded if code % len(SHAPES) in prefix.sizes))
                factor = price.restrict(choices[i][1], focused) / tilt**sum(code >= len(SHAPES) for code in focused)
                if not factor:
                    continue
                shape = coded
            candidates.append((shape, factor * prob[i] / proposal_prob[i]))
    if not candidates:
        raise Budget
    # A fixed stride with random offset preserves equal inclusion probability.
    paths = []
    weights = []
    limit = min(len(candidates), max(1, n // 3))
    u = rng.random()
    for k in range(limit):
        shape, weight = candidates[int((k + u) * len(candidates) / limit)]
        path = fixed + [(pools[s], pos) for s, pos in shape]
        if not all(row for row, _ in path):
            raise Budget
        paths.append(path)
        weights.append(weight)
    proposal.update(
        pilot=pilot,
        ordered=True,
        prepaid=focus,
        minimum=min(x[0] % 121 for x in choices),
        sizeGuide={
            "area": focus.number,
            "sampler": "cross",
            "counts": sorted({base.count(focus.number) + len(x[1]) for x in choices}),
            "states": len(prefix.nodes),
            "terms": prefix.nterms,
            "paths": len(paths),
            "paired": len(candidates),
            "proposed": count,
        },
    )
    return paths, weights


class OpenSlots(Slots):
    """Only physical anchors carry an observed quality during price assignment."""

    def __init__(self, layout, tiles, pilot):
        super().__init__(layout, tiles)
        self.layout = SimpleNamespace(items=layout.items, freq=pilot.freq)
        self.pilot = pilot
        self.open_quality = pilot.quality
        self.closed_grades = set()
        self.source = layout
        self.marked_grades = {t["x"] + 12*t["y"]: t["q"]
                              for t in tiles if not t.get("w") and t.get("q")}

    def pool(self, loc, j, freeze):
        if loc in self.pins:
            return (self.pins[loc],)
        g, c, w, h, _ = self.source.items[j]
        grade = g if loc in self.pilot.known else self.marked_grades.get(loc)
        cat = self.labels.get(loc, c if freeze else None)
        key = grade, cat, w, h
        if key not in self.pools:
            choices = tuple(
                i
                for k, q in enumerate(GRADES)
                if q not in self.closed_grades
                and (grade == q if grade else self.pilot.pi[k] > 0)
                for row in self.source.pool(q, cat, (w, h))
                for i in row[4]
                if self.source.items[i][1] not in self.excluded
            )
            if not choices:
                raise Limit
            self.pools[key] = choices
        return self.pools[key]


def cross(plan, bank, layout, at, tiles, weights, seed, prepaid, pilot):
    """MRV: pay the pivot, sparse category projections, then residual sums.

    A sampled category member is fixed before processing another scope. An
    unselected slot is a conditional catalogue excluding those categories.
    Both zero-membership and nonzero-membership probabilities enter the joint.
    """
    slots = OpenSlots(layout, tiles, pilot)
    ids = bank.ids.copy()
    assigned = np.zeros_like(ids, bool)
    rng = np.random.default_rng(seed)

    def rank(s):
        if s == prepaid:
            return (0, 0, 0)
        if s.axis == 3:
            count = (
                sum(s.goal(k) is not None for k in range(1, ids.shape[1] + 1))
                if s.mean
                else 1
            )
            return (1, count, s.number)
        # Optional grade means have the widest domains. Resolve these
        # while the shared catalogue is still common across replicates.
        return (2, int(not s.mean), s.number)

    try:
        # A largest-area witness strictly outside the paid pivot can
        # safely be drawn before category membership. Final likelihood
        # still pays one uniform tie choice, never the matching count twice.
        witness = (prepaid is not None and 8402 in plan.facts and
                   bank.a.max(axis=1).min() > prepaid.number)
        if witness:
            from .constraints import rank_draw
            ranked, assigned, tied = rank_draw(
                bank, slots.layout, at, tiles, weights, seed, 8402, plan.facts[8402], slots=slots)
            ids = ranked.ids.copy()
        for level, scope in enumerate(sorted(plan.scopes, key=rank)):
            if pilot.quality and not level:
                # Split a physical layout into three first-subtotal draws.
                # Each parent then gets four conditional completions. They
                # still form ONE 12-sample block for effective layout counts.
                ids, ratio = draw(
                    scope,
                    slots,
                    ids[::4],
                    at[::4],
                    assigned[::4],
                    weights[::4],
                    rng,
                    rep=3,
                    centered=True,
                    sparse=True,
                )
                ids = np.repeat(ids, 4, axis=0)
                ratio = np.repeat(ratio, 4)
            else:
                ids, ratio = draw(
                    scope,
                    slots,
                    ids,
                    at,
                    assigned,
                    weights,
                    rng,
                    centered=True,
                    sparse=pilot.quality,
                )
            if scope.axis == 2:
                slots.closed_grades.add(GRADES[scope.number - 1])
                slots.pools.clear()
            if scope.axis == 3:
                slots.excluded.add(CATS[scope.number - 1])
                slots.pools.clear()
            weights *= (ratio > 0) if scope == prepaid else ratio
            if not weights.any():
                return bank, "empty"
            assigned |= slots.in_scope(scope)[ids]
        result = type(bank)(ids, room=bank.room)
        if witness:
            matches = (tied & (result.v == plan.facts[8402])).sum(1)
            weights /= np.maximum(1, matches)
        weights *= pilot.correction(result)
        return result, "joint-quality" if pilot.quality else "joint-projection"
    except Limit:
        weights.fill(0)
        return bank, "projection-budget"
