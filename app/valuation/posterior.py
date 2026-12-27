"""Weighted summaries and occupancy evidence for a single posterior."""

from math import comb
import numpy as np
from game_rules import GRADES, ITEMS
from valuation.spatial import free_mask, FULL, vacancies, rect, scan_gap


def clean_tail(tiles, closed):
    """Only an uninterrupted prefix of complete footprints is order evidence."""
    if (
        closed != "CBA"
        or not tiles
        or any(t.get("region") or not t.get("w") for t in tiles)
    ):
        return 0
    rest = free_mask(tiles)
    filled = FULL ^ rest
    return rest.bit_count() if not (filled & (filled + 1)) else 0


def order_weight(known, extra):
    # Exchangeable order is a screening prior, not a game rule. Conditional
    # on the count, only 1/C(n+k,k) sequences place all unseen objects last.
    return 1 / comb(known + extra, extra)


def highest_breakdown(post):
    bank = post["source"]
    highest = bank.signal(8001)
    return {g: float(post["w"][highest == i].sum()) for i, g in enumerate(GRADES, 1)}


def quantiles(x, w, qs=(0.1, 0.5, 0.9)):
    order = x.argsort()
    cdf = w[order].cumsum()
    cdf[-1] = 1.0
    return [int(x[order[j]]) for j in np.searchsorted(cdf, qs)]


def display_density(values, weights, start, width):
    """Linear binning followed by Gaussian smoothing, for drawing only."""
    intervals = 160
    if not len(values):
        return [0] * (intervals + 1)
    x = (values.astype(float) - start) * (intervals / width)
    # A draw exactly on the right edge puts all its weight on the last node.
    left = np.minimum(np.floor(x).astype(int), intervals - 1)
    fraction = x - left
    grid = np.bincount(left, weights=weights * (1 - fraction), minlength=intervals + 1)
    grid += np.bincount(left + 1, weights=weights * fraction, minlength=intervals + 1)
    # Limit blur to 1–4 points on the small HUD. Keep separated modes visible.
    w = weights / weights.sum()
    variance = np.dot(w, (x - np.dot(w, x)) ** 2)
    sigma = np.clip(1.06 * np.sqrt(variance) * np.dot(w, w) ** .2, 1, 4)
    kernel = np.exp(-.5 * (np.arange(-12, 13) / sigma) ** 2)
    smooth = np.convolve(grid, kernel, mode="same")
    return np.rint(smooth * (255 / smooth.max())).astype(int).tolist()


def distribution(p):
    """Equal-width bins include all weighted draws. Upper edge is exclusive."""
    w = p["w"]
    v = p["v"]
    support = v[w > 0]
    lo = int(support.min())
    hi = int(support.max())
    span = max(5000, hi - lo)
    step = next(x * 10**i for i in range(2, 11) for x in (1, 2, 2.5, 5) if x * 10**i >= span / 21)
    step = int(step)
    start = max(0, lo // step * step)
    size = (hi - start) // step + 1
    if size < 10:
        start = max(0, start - (10 - size) // 2 * step)
        size = 10
    # Leave room for the two tails without changing any bin boundaries.
    if lo < hi:
        if start >= step:
            start -= step
            size += 1
        size += 1
    mass = np.bincount(((support - start) // step), weights=w[w > 0], minlength=size)
    result = dict(start=start, step=step, mass=(mass / mass.sum()).tolist(), mean=int(round(np.dot(v, w))))
    if lo == hi:
        result["point"] = lo
    else:
        result["density"] = display_density(support, w[w > 0], start, size * step)
    return result


def apply_scan_evidence(p, tiles, cover=None):
    gap = scan_gap(tiles, complete=True)
    if not gap:
        return
    inside, tail, needed = gap
    summary = p["scanGap"] = dict(inner=inside.bit_count(), tail=tail, forced=needed.bit_count(), mix=0.0)
    if not needed:
        return
    src = p["source"]
    fits = []
    for ids, loc in zip(src.ids[::12], p["at"][::12]):
        remaining = needed
        for ix, start in zip(ids, loc):
            if start < 0 or ITEMS[ix][0] not in ("S", "Z"):
                continue
            w, h = ITEMS[ix][2:4]
            remaining &= ~rect(int(start) % 12, int(start) // 12, w, h)
        fits.append(not remaining)
    w = p["w"]
    hit = np.repeat(fits, 12)
    mass = w[hit].sum()
    summary["baseRare"] = float(w[(src.q >= 4).any(1)].sum())
    if mass <= 0:
        return
    conditional = w * hit / mass
    by_layout = conditional.reshape(-1, 12).sum(1)
    count = 1 / np.dot(by_layout, by_layout)
    # Mixture of two possible game mechanisms, not an official drop rate.
    # Never override explicit observations. Temper when coverage is sparse.
    blend = 0.8 * min(1.0, count / 16.0)
    if cover is not None:
        # Proposal size is not evidence. Keep the unconstrained baseline
        # separate so the same guided draw never contributes to both priors.
        split, trust = cover
        base = w.copy()
        base[split:] = 0.0
        if base.sum() > 0:
            w = base / base.sum()
            blend *= trust
        else:
            blend = 1.0
        summary["baseRare"] = float(w[(src.q >= 4).any(1)].sum())
        summary["guided"] = True
    summary["mix"] = float(blend)
    w = (1 - blend) * w + blend * conditional
    p["w"] = w / w.sum()
    p["q"] = quantiles(p["v"], p["w"], (0.1, 0.25, 0.5, 0.9))
    p["ess"] = int(round(1 / np.dot(p["w"], p["w"])))
    summary["supported"] = round(count)
    p["scanHits"] = hit
    summary["innerCovered"] = float(p["w"][hit].sum())


def gap_detail(post):
    """Posterior marginals for the display only. Never create a visible tile."""
    summary = post.get("scanGap")
    if not summary or not summary.get("guided"):
        return summary
    if "_gap_detail" in post:
        return post["_gap_detail"]
    src = post["source"]
    w = post["w"]
    detail = dict(summary, multiS=float(w @ (src.n[3] >= 2)), blocks=[])
    # Use one representative per geometry, but integrate all 12 price draws.
    masses = w.reshape(-1, 12).sum(1)
    blocks = {}
    for j, (ids, loc) in enumerate(zip(src.ids[::12], post["at"][::12])):
        if not masses[j]:
            continue
        for col in np.flatnonzero(src.q[j * 12] == 4):
            start = int(loc[col])
            if start < 0 or start in post["visible_positions"]:
                continue
            width, height = ITEMS[ids[col]][2:4]
            blocks.setdefault((start, width, height), []).append((j, col))
    for (start, width, height), entries in blocks.items():
        rows, cols = map(np.asarray, zip(*entries))
        chance = float(masses[rows].sum())
        # Strict majorities cannot overlap. Less certain shapes stay unmarked.
        if chance <= 0.5:
            continue
        ix = (rows[:, None] * 12 + np.arange(12)).ravel()
        prices = src.v[ix, np.repeat(cols, 12)]
        median = quantiles(prices, w[ix] / chance, (0.5,))[0]
        detail["blocks"].append(
            dict(
                x=start % 12,
                y=start // 12,
                w=width,
                h=height,
                probability=min(1.0, chance),
                median=median,
            )
        )
    post["_gap_detail"] = detail
    return detail


def gap_estimate(tiles, p, facts=None):
    # Each layout has 12 price draws. Geometry, grade and location are shared.
    holes, tail = vacancies(tiles)
    scan = scan_gap(tiles)
    if scan:
        holes, tail, needed = scan
        if p.get("ordered"):
            needed = holes
    elif clean_tail(tiles, "CB"):
        holes, tail, needed = 0, free_mask(tiles).bit_count(), 0
    else:
        needed = 0
    n = holes.bit_count()
    mass = p["w"].reshape(-1, 12).sum(1)
    filled = np.zeros((len(mass), 3), dtype=int)
    source = p["source"]
    for j, (row, loc) in enumerate(zip(source.ids[::12], p["at"][::12])):
        if not mass[j]:
            continue
        for key, at in zip(row, loc):
            if at < 0:
                continue
            q, _, w, h, _ = ITEMS[key]
            if q not in "ASZ":
                continue
            hit = rect(int(at) % 12, int(at) // 12, w, h) & holes
            filled[j, "ASZ".index(q)] += hit.bit_count()
    empty = n - filled.sum(1)
    assert np.all(empty >= 0)
    detail = {}
    if facts and 8103 in facts and scan and all(t.get("q") in ("C", "B") for t in tiles):
        rare = source.qa[3] + source.qa[4]
        minimum = max(0, needed.bit_count() - int(facts[8103]))
        detail = dict(
            knownA=int(facts[8103]),
            ordered=needed.bit_count(),
            minRare=minimum,
            fullHoleRare=max(0, n - int(facts[8103])),
            orderedWeight=p.get("orderedWeight", 0.0),
            hasRare=float(p["w"][rare > 0].sum()),
            rareCells=quantiles(rare, p["w"]),
        )
    return dict(
        inner=n,
        tail=tail,
        a=quantiles(filled[:, 0], mass),
        **detail,
        meanA=round(float(mass @ filled[:, 0]), 2),
        meanRare=round(float(mass @ filled[:, 1:].sum(1)), 2),
        meanEmpty=round(float(mass @ empty), 2),
        allA=min(1.,float(mass[filled[:, 0] == n].sum())) if n else None,
        anyRare=min(1.,float(mass[filled[:, 1:].sum(1) > 0].sum())),
    )

def reweight(bank,p):
    if not p or not hasattr(bank,'item_log_ratio'):return p
    # Condition only on what this stage actually knows. Fixed items have
    # identical factors across draws and hence cancel during normalization.
    ids=p['source'].ids
    log=bank.item_log_ratio[ids].sum(1)
    w=p['w'];active=w>0
    if not active.any():return p
    center=np.average(log,weights=w)
    mult=np.exp(np.clip(log-center,-1.5,1.5))
    new=w*mult;new/=new.sum()
    ess=round(1/float(new@new))
    layouts=round(1/float(np.sum(new.reshape(-1,12).sum(1)**2))) if 'layouts' in p else None
    if ess<min(p['ess'],32) or (layouts is not None and layouts<min(p['layouts'],12)):return p
    p.update(w=new,q=quantiles(p['v'],new,(.1,.25,.5,.9)),ess=ess,itemPrior=bank.prior_sample)
    if layouts is not None:p['layouts']=layouts
    if 'scanHits' in p:p['scanGap']['innerCovered']=float(new[p['scanHits']].sum())
    return p


def compress(v,w,n=96):
    # Integrate the inverse CDF across each stratum. A tiny high-price tail
    # retains its contribution to the mean even below the quantile spacing.
    order=np.argsort(v)
    order=order[w[order]>0]
    mass=w[order]/w[order].sum()
    cdf=mass.cumsum();cdf[-1]=1
    integral=np.interp(np.linspace(0,1,n+1),np.r_[0.,cdf],np.r_[0.,(mass*v[order]).cumsum()])
    return np.round(np.diff(integral)*n,6)
