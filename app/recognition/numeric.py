"""Validate decoded evidence independently of sampled boxes and bidding policy."""
from functools import lru_cache
from math import isfinite

from game_rules import CARDS, GRADES, ITEMS, clue_member


@lru_cache(None)
def limits(key):
    _, axis, number = (CARDS[key]["args"] + [0])[:3]
    rows = [(w*h, p) for g,c,w,h,p in ITEMS if axis in (6,7) or clue_member(axis, number, (g,c,w,h,p))]
    areas, prices = zip(*rows)
    return (min(prices), max(prices), 120 // min(areas), frozenset(areas),
            frozenset(prices), min(p/a for a,p in rows), max(p/a for a,p in rows))


@lru_cache(2048)
def feasible(key, value):
    """Necessary conditions only. Never reject a clue on a sampler timeout."""
    if key not in CARDS or CARDS[key]["f"] != 8:
        return False
    if key == 8001:
        return value in tuple(GRADES)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value) or value < 0:
        return False
    op, axis = CARDS[key]["args"][:2]
    lo, hi, capacity, areas, prices, low_cell, high_cell = limits(key)
    if axis in (6,7):
        return value in (areas if op == 3 else prices)
    if not value:
        return axis != 1
    if op == 1:
        return value <= capacity and int(value) == value
    if op == 3:
        return min(areas) <= value <= 120 and int(value) == value
    if op == 2:
        return value % 50 == 0 and lo <= value <= 120 * high_cell + 1e-6
    if op == 7:
        lo, hi, capacity = low_cell, high_cell, 120
    if not lo - .00501 <= value <= hi + .00501:
        return False
    # A rounded mean must admit at least one possible denominator.
    return any(abs(round(n*value/50)*50 - n*value) <= .00501*n for n in range(1,capacity+1))


class NumericEvidence:
    """Vote per receipt. A reviewed history row is already independently double-read."""
    def __init__(self):
        self.pending = {}
        self.support = {}
        self.reviewed = set()
        self.revised = set()

    def accept(self, key, value, source, old, owner, audit, history=False):
        token = (*source, key)
        if not feasible(key, value):
            self.pending.pop(token, None)
            if value is not None:
                audit.setdefault("rejectedAmounts", []).append(dict(id=key, amount=value))
            return False
        if history:
            votes = 2
        else:
            prev, n = self.pending.get(token, (None,0))
            votes = n+1 if prev == value else 1
            self.pending[token] = value,votes
            if votes < 2:
                return False
        if old is not None and old != value:
            # Different random draws from tied maxima can legitimately disagree.
            same = owner == source
            inferred = owner[0] in ("outline","derived") and source[0] != "derived"
            prior = self.support.get(key, 0)
            repair = inferred or not feasible(key, old)
            if history and (same or key not in (8106,8401,8402)):
                # A cached drawer read must not accumulate votes. Even after
                # a previous revision, allow independent live corroboration.
                candidate, count = self.pending.get(token, (None, 0))
                corroborated = candidate == value and count >= 2
                repair |= corroborated or (key not in self.reviewed and 0 < prior <= 2)
            elif (same and source[0] != "derived" and key not in self.reviewed
                  and key not in self.revised):
                # Ignore a short run of animation noise. A second reversal
                # requires the history drawer as an independent source.
                repair |= votes >= max(5, prior + 2)
            if not repair:
                audit["value_conflict"] = dict(id=key, source=source[0], round=source[1], amount=value)
                return False
            self.revised.add(key)
            self.support.pop(key,None)
            audit.setdefault("correctedAmounts", []).append(
                dict(id=key, before=old, after=value, votes=votes, history=history))
        if history:
            self.reviewed.add(key)
        self.support[key] = max(self.support.get(key,0), votes)
        return True
