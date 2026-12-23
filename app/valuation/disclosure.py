"""Condition one request on the selection mechanism of the visible tiles."""

from copy import copy
from functools import lru_cache
import numpy as np

from game_rules import GRADES, CATS, PUBLIC
from .posterior import quantiles


@lru_cache(32)
def _restricted(layout, categories, counts, prior):
    # A proposal cache key includes its Layouts identity. Never modify the
    # shared layout or invalidate the regular solver running on another thread.
    selected = copy(layout)
    selected.complete_categories = categories
    selected.category_known = counts
    return selected


def restrict(bank, tiles, categories, weighted):
    counts = (
        tuple(
            sum(t.get("q") == q and t.get("c") in categories for t in tiles)
            for q in GRADES
        )
        if weighted
        else ()
    )
    alt = copy(bank)
    layout = bank.layout
    version = (
        tuple(map(tuple, layout.profiles)),
        tuple(map(tuple, getattr(layout, "local_counts", ()))),
        tuple(getattr(layout, "s_counts", ())),
    )
    alt.layout = _restricted(layout, frozenset(categories), counts, version)
    return alt


def category_mask(categories, bank, tiles):
    # A subsequent overlapping subtotal or price draw might have reintroduced
    # a category through a different catalogue pool. Verify *all* positive rows.
    valid = np.ones(len(bank.c), dtype=bool)
    for c in categories:
        expected = sum(t.get("c") == c for t in tiles)
        valid &= (bank.c == CATS.index(c) + 1).sum(1) == expected
    return valid


def enforce(layout, bank, tiles, weights):
    categories = getattr(layout, "complete_categories", ())
    if categories:
        weights *= category_mask(categories, bank, tiles)


def grade_likelihood(counts, seen):
    """Without replacement. The ordering constant cancels after normalization."""
    population = counts.sum(axis=1)
    probability = np.ones(len(counts))
    used = 0
    for j, k in enumerate(seen):
        for t in range(k):
            probability *= np.maximum(0.0, counts[:, j] - t) / np.maximum(
                1.0, population - used
            )
            used += 1
    return probability


def random_grade_prior(bank, post, tiles, facts):
    """Balance a confirmed random grade sample with this venue's dated counts.

    Do not reuse this likelihood for complete categories. In particular, a price
    clue is not a random selection. Never fit a target from a price-conditioned
    posterior and never add support or relax effective sample requirements.
    """
    if (
        bank.room == PUBLIC.name
        or not hasattr(bank, "layout")
        or post.get("regions")
        or post.get("closed")
        or post.get("gradeGuide")
        or any(k not in range(8202, 8207) for k in facts)
    ):
        return
    counts = np.asarray(bank.layout.profiles, dtype=float)
    totals = np.asarray(bank.total, dtype=float)
    if counts.shape != (len(totals), 5) or len(totals) < 2:
        return
    seen = [sum(t["q"] == g for t in tiles) for g in GRADES]
    prob = grade_likelihood(counts, seen)
    for k, number in facts.items():
        delta = np.sqrt(counts[:, k - 8202] + 0.375) - np.sqrt(number + 0.375)
        prob *= np.exp(-2 * delta**2)
    if not prob.sum():
        return
    v, w = post["v"], post["w"]
    width = 1.06 * float(totals.std()) * len(totals) ** (-0.2)
    if width <= 0 or np.ptp(v[w > 0]) == 0:
        return
    grid = np.linspace(float(v.min()), float(v.max()), 513)

    def density(samples):
        return np.exp(-0.5 * ((grid[:, None] - samples) / width) ** 2)

    order = np.argsort(v)
    cum = w[order].cumsum()
    cum[-1] = 1.0
    ancestors = v[order[np.searchsorted(cum, (np.arange(512) + 0.5) / 512)]]
    ratio = (density(totals) @ (prob / prob.sum())) / np.maximum(
        1e-12, density(ancestors).mean(1)
    )
    mass = w * np.interp(v, grid, ratio)
    if not mass.sum() or not np.isfinite(mass).all():
        return
    mass /= mass.sum()
    grouped = mass.reshape(-1, 12).sum(axis=1)
    ess = round(1 / float(mass @ mass))
    layouts = round(1 / float(grouped @ grouped))
    if ess < 10 or layouts < 5:
        return
    post.update(
        w=mass,
        q=quantiles(v, mass, (0.1, 0.25, 0.5, 0.9)),
        ess=ess,
        layouts=layouts,
        randomGrades=len(tiles),
    )
