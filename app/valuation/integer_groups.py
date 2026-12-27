"""Bounded exact search for fully disclosed categories and dense crossing means."""

from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import prod
from game_rules import CATS, GRADES, ITEMS
from valuation.constraints import Plan
from grid_geometry import FULL, free_mask, rect

P = [p // 50 for q, c, w, h, p in ITEMS]


def groups(i):
    q, c, w, h, p = ITEMS[i]
    return (c, q if q in "ASZ" else "low", w * h if w * h in (1, 2, 4, 6) else "big")


G = list(map(groups, range(len(P))))


def axis(s):
    return (
        {2: GRADES, 3: CATS}.get(s.axis, [None] * 12)[s.number - 1]
        if s.axis != 5
        else s.number
    )


@lru_cache(2048)
def reachable(prices, n, limit):
    if not n:
        return 1
    if not prices or n * prices[0] > limit:
        return 0
    prev = reachable(prices, n - 1, limit)
    out = 0
    for p in prices:
        out |= prev << p
    return out & ((1 << (limit + 1)) - 1)


def possible(pool, n, v):
    if v < 0 or not n:
        return n == v == 0
    if not pool:
        return False
    prices = tuple(sorted({P[i] for i in pool if P[i] <= v}))
    return bool(reachable(prices, n, v) >> v)


def options(pool, n, v):
    if not n:
        if not v:
            yield ()
        return
    checkpoint()
    for j, i in enumerate(pool):
        if P[i] > v:
            break
        if possible(pool[j:], n - 1, v - P[i]):
            for rest in options(pool[j:], n - 1, v - P[i]):
                yield (i,) + rest


def equations(pool, targets, labels):
    checkpoint()
    if not targets:
        yield ()
        return
    while True:
        kept = [
            i
            for i in pool
            if all(k in targets and P[i] <= targets[k][1] for k in labels[i])
        ]
        domains = {k: [i for i in kept if k in labels[i]] for k in targets}
        for k in sorted(domains, key=lambda k: targets[k][0]):
            n, v = targets[k]
            d = domains[k]
            if not possible(d, n, v):
                return
            vals = tuple(sorted(set(P[i] for i in d)))
            mask = reachable(vals, n - 1, v)
            kept = [i for i in kept if k not in labels[i] or (mask >> (v - P[i])) & 1]
        if len(kept) == len(pool):
            break
        pool = kept
    k = min(targets, key=lambda k: len(domains[k]) ** targets[k][0])
    for line in options(domains[k], *targets[k]):
        checkpoint()
        nxt = targets.copy()
        for i in line:
            for b in labels[i]:
                n, v = nxt[b]
                nxt[b] = (n - 1, v - P[i])
        if any(n < 0 or v < 0 or (n == 0) != (v == 0) for n, v in nxt.values()):
            continue
        for rest in equations(kept, {k: x for k, x in nxt.items() if x[0]}, labels):
            yield line + rest


def visible(tiles, goals):
    groups = defaultdict(list)
    for j, t in enumerate(tiles):
        pool = [
            i
            for i, r in enumerate(ITEMS)
            if r[:4] == [t[k] for k in ("q", "c", "w", "h")]
        ]
        groups[t["c"]].append((j, list({P[i]: i for i in pool}.values())))
    choices = []
    for k, rows in groups.items():
        target = goals[k].goal(len(rows)) if k in goals else None
        if k in goals and target is None:
            return
        seen = set()
        lines = []
        for ids in product(*(x[1] for x in rows)):
            checkpoint()
            if target is not None and sum(P[i] for i in ids) != target:
                continue
            signature = tuple(sorted(ids))
            if signature in seen:
                continue
            seen.add(signature)
            lines.append(dict(zip((x[0] for x in rows), ids)))
        choices.append(lines)
    for combo in product(*choices):
        line = {j: i for d in combo for j, i in d.items()}
        yield tuple(line[j] for j in range(len(tiles)))


def solve(tiles, facts, cats):
    goals = {axis(s): s for s in Plan(facts).scopes}
    hidden = [c for c in CATS if c not in cats]
    if not set(hidden) <= goals.keys():
        return
    gradeset = [g for g in "ZAS" if g in goals]
    sizeset = [a for a in (1, 2, 6, 4) if a in goals]
    labels = [
        (c, q if q in gradeset else "low", a if a in sizeset else "big")
        for c, q, a in G
    ]
    unique = {}
    for i, (q, c, w, h, p) in enumerate(ITEMS):
        if c in hidden:
            unique[q, c, w, h, p] = i
    pool = sorted(unique.values(), key=P.__getitem__)
    by = {
        k: [i for i in pool if k in labels[i]]
        for k in hidden + list("ASZ") + [1, 2, 4, 6, "big", "low"]
    }
    big = [ITEMS[i][2] * ITEMS[i][3] for i in by["big"]]
    max_big = max(big, default=0)
    min_big = min(big, default=0)
    space = free_mask(tiles)
    lo = (FULL ^ space).bit_length() - (120 - space.bit_count())

    def pairs(k, nmax, vis=()):
        known = [i for i in vis if k in labels[i]]
        for n in range(nmax + 1):
            if k in gradeset and facts.get(
                8202 + GRADES.index(k), n + len(known)
            ) != n + len(known):
                continue
            v = goals[k].goal(n + len(known))
            if v is not None:
                v -= sum(P[i] for i in known)
                if (
                    n == 0
                    and v == 0
                    or n
                    and by[k]
                    and n * P[by[k][0]] <= v <= n * P[by[k][-1]]
                ):
                    yield n, v

    limit = space.bit_count()
    mins = {
        k: next((x for x in pairs(k, limit) if possible(by[k], *x)), None)
        for k in hidden
    }
    if not all(mins.values()):
        return
    cap = min(limit, int(facts.get(8201, 120)) - len(tiles))
    if cap < sum(x[0] for x in mins.values()):
        return

    def vectors(keys, vis, bounds=False):
        opts = [
            list(pairs(k, min(cap, limit // k if bounds else cap), vis)) for k in keys
        ]
        for line in product(*opts):
            checkpoint()
            n = sum(x[0] for x in line)
            if n > cap:
                continue
            area = sum(k * x[0] for k, x in zip(keys, line)) if bounds else 0
            if area <= limit:
                yield n, sum(x[1] for x in line), area, dict(zip(keys, line))

    def catlines():
        opts = {k: dict(pairs(k, cap)) for k in hidden}
        order = sorted(hidden, key=lambda k: len(opts[k]))

        def branch(j, left):
            k = order[j]
            if j == len(order) - 1:
                if left in opts[k]:
                    yield {k: (left, opts[k][left])}
                return
            rest = sum(mins[t][0] for t in order[j + 1 :])
            for m, v in opts[k].items():
                if m > left - rest:
                    break
                if m < mins[k][0]:
                    continue
                for d in branch(j + 1, left - m):
                    yield {**d, k: (m, v)}

        for n in range(
            cap if 8201 in facts else sum(x[0] for x in mins.values()), cap + 1
        ):
            for d in branch(0, n):
                yield n, sum(x[1] for x in d.values()), 0, d

    for vis in visible(tiles, goals):
        grades = list(vectors(gradeset, vis))
        sizes = list(vectors(sizeset, vis, True))

        from functools import lru_cache

        @lru_cache(130)
        def eligible(n):
            return [
                (m, v, d)
                for m, v, area, d in sizes
                if m <= n
                and area + min_big * (n - m) <= limit
                and area + max_big * (n - m) >= lo
            ]

        def match(n, total, last):
            mi = P[by[last][0]] if by[last] else 0
            ma = P[by[last][-1]] if by[last] else 0
            for m, v, d in eligible(n):
                left = n - m
                money = total - v
                if left < 0 or not mi * left <= money <= ma * left:
                    continue
                if last == "big" and not possible(by[last], left, money):
                    continue
                yield {**d, last: (left, money)}

        from bisect import bisect_right

        # For fixed n, the residual unpriced grades have bounded prices.
        # Index the feasible total intervals by lower endpoint.
        @lru_cache(130)
        def indexed(n):
            mi = P[by["low"][0]] if by["low"] else 0
            ma = P[by["low"][-1]] if by["low"] else 0
            entries = sorted(
                (
                    (v + mi * (n - m), v + ma * (n - m), m, v, d)
                    for m, v, _, d in grades
                    if m <= n
                ),
                key=lambda r: r[0],
            )
            top = 0
            maxima = []
            for x in entries:
                top = max(top, x[1])
                maxima.append(top)
            return [x[0] for x in entries], maxima, entries

        def matchgrade(n, total):
            starts, maxima, entries = indexed(n)
            j = bisect_right(starts, total) - 1
            while j >= 0 and maxima[j] >= total:
                _, upper, m, v, d = entries[j]
                if upper >= total:
                    yield {**d, "low": (n - m, total - v)}
                j -= 1

        for n, total, _, counts in catlines():
            checkpoint()
            for grade in matchgrade(n, total):
                for size in match(n, total, "big"):
                    targets = {**counts, **grade, **size}
                    for line in equations(
                        pool, {k: x for k, x in targets.items() if x[0]}, labels
                    ):
                        yield vis, line


@lru_cache(2)
def cover_search(shapes):
    # Prefix completion depends only on the remaining free cells and oriented
    # rectangle multiplicities, not on prices, item IDs or previous placements.
    from valuation.spatial import positions

    masks = tuple(
        tuple(
            rect(p % 12, p // 12, w, h) if p % 12 + w <= 12 and p // 12 + h <= 10 else 0
            for p in range(120)
        )
        for w, h in shapes
    )
    calls = 0

    @lru_cache(60000)
    def feasible(bits, counts):
        nonlocal calls
        calls += 1
        if calls % 256 == 0:
            checkpoint()
        if not bits:
            return True
        p = (bits & -bits).bit_length() - 1
        for j, n in enumerate(counts):
            if n:
                w, h = shapes[j]
                if w * h == 1:
                    return True
                if w * h >= 6 and positions(bits, w, h).bit_count() < n:
                    return False
                break
        for j, n in enumerate(counts):
            mask = masks[j][p]
            if (
                n
                and mask
                and (mask & bits) == mask
                and feasible(bits ^ mask, counts[:j] + (n - 1,) + counts[j + 1 :])
            ):
                return True
        return False

    return feasible


def packing(tiles, line, limit=144):
    """Generate distinct rectangle covers of the occupied prefix, no empty holes."""
    groups = defaultdict(list)
    for j, i in enumerate(line):
        groups[tuple(ITEMS[i][2:4])].append(j)
    free = free_mask(tiles)
    area = (
        120 - free.bit_count() + sum(w * h * len(js) for (w, h), js in groups.items())
    )
    if area > 120 or (FULL ^ free).bit_length() > area:
        return
    slots = [-1] * len(line)
    shapes = sorted(groups, key=lambda s: (-prod(s), s))
    masks = {
        s: [
            (
                rect(p % 12, p // 12, *s)
                if p % 12 + s[0] <= 12 and p // 12 + s[1] <= 10
                else 0
            )
            for p in range(area)
        ]
        for s in shapes
    }

    feasible = cover_search(tuple(shapes))

    def walk(bits, counts):
        if not bits:
            yield tuple(slots)
            return
        p = (bits & -bits).bit_length() - 1
        for j, n in enumerate(counts):
            s = shapes[j]
            mask = masks[s][p]
            if n and mask and (mask & bits) == mask:
                nxt = counts[:j] + (n - 1,) + counts[j + 1 :]
                if feasible(bits ^ mask, nxt):
                    slots[groups[s][n - 1]] = p
                    yield from walk(bits ^ mask, nxt)

    from itertools import islice

    yield from islice(
        walk(free & ((1 << area) - 1), tuple(len(groups[s]) for s in shapes)), limit
    )


def match_marks(tiles, cats, vis, line):
    # The incomplete categories were left entirely open in numeric search.
    # Reattach observations by identity, grade, category and spatial coverage.
    from valuation.spatial import positions

    marks = [(j, t) for j, t in enumerate(tiles) if t["c"] not in cats]
    fixed = [(j, t) for j, t in enumerate(tiles) if t["c"] in cats]
    ids = [None] * len(tiles)
    placed = list(tiles)
    for (j, t), i in zip(fixed, vis):
        ids[j] = i

    def step(a, left):
        checkpoint()
        if a == len(marks):
            yield tuple(ids), placed[:], left
            return
        j, t = marks[a]
        seen = set()
        free = free_mask(placed[:j] + placed[j + 1 :])
        x, y = t["x"], t["y"]
        for k, i in enumerate(left):
            if i in seen:
                continue
            seen.add(i)
            q, c, w, h, p = ITEMS[i]
            if t["c"] != c or t.get("q", q) != q:
                continue
            if t.get("w") and (w, h) != (t["w"], t["h"]):
                continue
            if positions(free, w, h) & (1 << (12 * y + x)):
                ids[j] = i
                placed[j] = dict(t, w=w, h=h)
                yield from step(a + 1, left[:k] + left[k + 1 :])
                placed[j] = t

    yield from step(0, line)


def _proposal(layout, tiles, plan):
    import numpy as np

    cats = getattr(layout, "complete_categories", ())
    if (
        len(cats) < 2
        or not tiles
        or any(
            t.get("c") not in CATS
            or any(k in t for k in ("region", "itemId", "topCell"))
            or (t["c"] in cats and not all(t.get(k) for k in ("w", "h", "q")))
            for t in tiles
        )
    ):
        return
    if any(
        not (8201 <= k <= 8206 or 8303 <= k <= 8311 or 8500 <= k < 8600)
        for k in plan.facts
    ):
        return
    if len(cats) == len(CATS) or len(plan.scopes) < 8:
        return
    fixed = [t for t in tiles if t["c"] in cats]
    rows = []
    locations = []
    totals = set()
    seen = set()
    impossible = set()
    for vis, line in solve(fixed, plan.facts, cats):
        total = sum(P[i] for i in vis + line)
        if total in totals and len(rows) >= 168:
            continue
        count = 0
        for prefix, placed, other in match_marks(tiles, cats, vis, line):
            ids = prefix + other
            if any(
                8202 <= k <= 8206
                and sum(ITEMS[i][0] == GRADES[k - 8202] for i in ids) != v
                for k, v in plan.facts.items()
            ):
                continue
            starts = tuple(t["x"] + 12 * t["y"] for t in placed)
            signature = (
                free_mask(placed),
                tuple(sorted(tuple(ITEMS[i][2:4]) for i in other)),
            )
            if signature in impossible:
                continue
            fit = False
            for pos in packing(placed, other, 256):
                fit = True
                totals.add(total)
                if len(totals) > 1:
                    return
                key = tuple(
                    sorted((p, *ITEMS[i][2:4]) for i, p in zip(ids, starts + pos))
                )
                if key in seen:
                    continue
                seen.add(key)
                rows.append(ids)
                locations.append(starts + pos)
                count += 1
                if count == 12:
                    break
            if not fit:
                impossible.add(signature)
            if count == 12:
                break
        if 0 < count < 12:
            del rows[-count:]
            del locations[-count:]
    if len(rows) < 60:
        return
    m = max(map(len, rows))
    return (
        np.array([x + (len(ITEMS),) * (m - len(x)) for x in rows], np.uint16),
        np.full(len(rows), 1 / len(rows)),
        np.array([x + (-1,) * (m - len(x)) for x in locations], np.int16),
    )


from contextvars import ContextVar
from time import monotonic
from valuation.work import checkpoint as cancel_check

deadline = ContextVar("integer_deadline", default=float("inf"))


class Exhausted(Exception):
    pass


def checkpoint():
    cancel_check()
    if monotonic() > deadline.get():
        raise Exhausted


def proposal(layout, tiles, plan):
    # Run once, on the weighted selection attempt. Leave recovery to the sampler.
    if not getattr(layout, "category_known", ()):
        return None
    token = deadline.set(monotonic() + 5)
    try:
        return _proposal(layout, tiles, plan)
    except Exhausted:
        return None
    finally:
        deadline.reset(token)
