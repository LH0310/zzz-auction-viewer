"""Joint grade-count prior. Profiles are mixture centres, never admissibility lists."""

from functools import lru_cache

import numpy as np
from game_rules import GRADES


def normalized(p):
    total = p.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("品质件数与剩余空间或总件数冲突")
    return p / total


@lru_cache(maxsize=16)
def kernels(rows):
    # A common latent box preserves correlations. Conditional discrete
    # Laplace kernels have positive tails even for a constant column.
    # Scott's bandwidth with a half-count spread across recorded items.
    profiles = np.array(rows)
    n, d = profiles.shape
    # Bound overdispersion of a single component by Poisson variance.
    # Between-box variation is already present in the mixture of centres.
    variance = np.minimum(profiles.var(axis=0), profiles.mean(axis=0))
    variance = (variance + 0.5 / profiles.sum().clip(min=1)) * n ** (-2 / (d + 4))
    ratio = variance / (1 + variance + np.sqrt(1 + 2 * variance))
    k = np.arange(121)
    weights = np.exp(
        np.maximum(-700, np.log(ratio)[:, None, None] * abs(profiles.T[:, :, None] - k))
    )
    return weights / weights.sum(axis=2, keepdims=True)


def stratified(prob, n, rng):
    """Oversample rare strata and return their importance correction."""
    proposal = normalized(np.sqrt(prob))
    cdf = proposal.cumsum()
    cdf[-1] = 1.0
    indices = np.searchsorted(cdf, (np.arange(n) + rng.random()) / n, side="right")
    return indices, prob[indices] / proposal[indices]


def stratify(layout):
    return bool(getattr(layout, "wide", False) and getattr(layout, "complete_categories", ()))


def quantile_grid(rng, shape):
    """Independent random permutation per row, independent jitter per stratum."""
    ranks = rng.random(shape).argsort(axis=1)
    return (ranks + rng.random(shape)) / shape[1]


class CountPrior:
    """Each column is the number still to place, after reserved objects."""

    def __init__(self, layout, observed, exact, lower, feasible, capacity):
        self.observed = np.asarray(observed, int)
        self.capacity = capacity
        self.axes = []
        rows = tuple(map(tuple, layout.profiles)) + getattr(layout, "local_counts", ())
        profiles = np.asarray(rows)
        self.order = None
        if stratify(layout):
            # Only order mixture centres. The exact likelihood still determines
            # interval lengths, including centres far from the historical mean.
            prices = np.array([item[-1] for item in layout.items])
            means = []
            for grade in GRADES:
                idx = [i for i, item in enumerate(layout.items) if item[0] == grade]
                means.append(np.average(prices[idx], weights=layout.freq[idx]))
            self.order = np.argsort(profiles @ means, kind="stable")
        for j, (g, kernel) in enumerate(zip(GRADES, kernels(rows))):
            start = self.observed[j]
            domain = np.arange(start, min(120, start + capacity) + 1)
            ok = domain >= lower[j]
            if g in feasible:
                ok &= np.isin(domain, feasible[g])
            if g in exact:
                ok &= domain == exact[g]
            axis = kernel[:, domain] * ok
            # Exact common-grade observations identify similar historical
            # boxes on a variance-stabilized count scale.
            if g in exact and j < 3:
                delta = np.sqrt(profiles[:, j] + 0.375) - np.sqrt(exact[g] + 0.375)
                axis = np.exp(-2 * delta[:, None] ** 2) * ok
            if not axis.any():
                raise ValueError(g + " 级件数与格盘冲突")
            self.axes.append(axis / axis.max())
        # A batch exposes every item in its category. If it contains k items
        # of a grade, there are choose(n, k) selections among n positions.
        # Unseen slots separately exclude those categories. Never apply this
        # factor to an arbitrary set of labels, or to a random grade card.
        for j, k in enumerate(getattr(layout, "category_known", ())):
            if not k:
                continue
            n = self.observed[j] + np.arange(self.axes[j].shape[1], dtype=float)
            combinations = np.ones_like(n)
            for t in range(k):
                combinations *= np.maximum(0, n - t) / (t + 1)
            axis = self.axes[j] * combinations
            if not axis.any():
                raise ValueError("已知品类与品质件数不符")
            self.axes[j] = axis / axis.max()
        self.mass = normalized(np.prod([a.sum(1) for a in self.axes], axis=0))

    def means(self):
        return np.array(
            [self.mass @ ((a @ np.arange(a.shape[1])) / a.sum(1)) for a in self.axes]
        )

    def table(self, d, minimum, total):
        """Integrate out the historical row for every open A/S/Z triple."""
        if d not in (2, 3):
            raise ValueError("需要已确认的 C/B 轮廓")
        a, s, z = self.axes[2:]
        fixed = self.axes[0][:, 0] * self.axes[1][:, 0]
        # Compute the tensor as one matrix product, not a loop over triples.
        az = (a[:, :, None] * z[:, None, :]).reshape(len(a), -1)
        probs = ((s.T * fixed) @ az).reshape(s.shape[1], a.shape[1], z.shape[1])
        si, ai, zi = np.ogrid[: s.shape[1], : a.shape[1], : z.shape[1]]
        size = si + ai + zi
        ok = (size >= minimum) & (size <= self.capacity)
        if total is not None:
            ok &= size == total
        i, j, k = np.nonzero(ok & (probs > 0))
        counts = np.column_stack((np.zeros((len(i), 2), int), j, i, k))
        return counts, normalized(probs[i, j, k])

    def draw(self, n, minimum, total, seed):
        """Partial reveals may have five unknown grades. Convolve remaining
        count laws, then sample backwards conditional on the total, avoiding
        a 121**5 tensor and any post-hoc repair of a sampled grade."""
        rng = np.random.default_rng(seed)
        size = self.capacity + 1
        suffix = [np.ones((len(self.mass), 1))]
        for a in reversed(self.axes):
            nxt = np.array([np.convolve(x, y)[:size] for x, y in zip(a, suffix[-1])])
            suffix.append(nxt / nxt.max() if nxt.any() else nxt)
        joint = suffix.pop()
        lengths = np.arange(joint.shape[1])
        joint[:, lengths < minimum] = 0
        if total is not None:
            joint[:, lengths != total] = 0
        group, left = np.unravel_index(
            rng.choice(joint.size, n, p=normalized(joint.ravel())), joint.shape
        )
        out = np.empty((n, 5), int)
        for j, a in enumerate(self.axes[:-1]):
            rest = suffix.pop()
            cols = np.arange(min(a.shape[1], left.max() + 1))
            balance = left[:, None] - cols
            possible = (balance >= 0) & (balance < rest.shape[1])
            w = (
                a[group[:, None], cols]
                * rest[group[:, None], balance.clip(0, rest.shape[1] - 1)]
                * possible
            )
            cdf = w.cumsum(1)
            if not np.all(cdf[:, -1] > 0):
                from .ordered import SearchExhausted
                raise SearchExhausted("件数条件分布为空")
            out[:, j] = (cdf <= rng.random((n, 1)) * cdf[:, -1:]).sum(1)
            left -= out[:, j]
        out[:, 4] = left
        return out + self.observed
