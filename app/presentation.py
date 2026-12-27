"""Serialize a pricing result for the overlay. No screen or strategy access."""

from math import ceil

import numpy as np
from game_rules import GRADES, NEWCOMER_RULES, PUBLIC, ROLES, WEALTHY, txt
from grid_geometry import free_mask
from valuation.posterior import distribution, display_density, gap_detail, highest_breakdown, quantiles


# Fixed across rounds, games and restarts. These are the linear ranges in coins,
# independent of bid ceilings and of the samples used for each estimate.
WEALTHY_TICKS = (3_000_000, 6_000_000, 9_000_000, 12_000_000)
PRICE_BOUNDS = {
    PUBLIC.name: (0, 600_000),
    NEWCOMER_RULES.name: (0, 12_000_000),
    WEALTHY.name: (WEALTHY_TICKS[0], WEALTHY_TICKS[-1]),
}


class PriceAxis:
    """Keep display plots separate from the full decision histograms."""

    def __init__(self, venue=PUBLIC.name):
        self.bounds = PRICE_BOUNDS[venue]
        self.plots = []

    @staticmethod
    def prepare(post, venue):
        # Use the sampler job's own venue, even if the reader has moved on.
        bounds = PRICE_BOUNDS[venue or PUBLIC.name]
        hist = post["_hist"] = distribution(post)
        post["_projection"] = hist, bounds, PriceAxis.plot(hist, post, bounds)

    @staticmethod
    def plot(hist, post, bounds):
        start, knee = bounds
        v, w = post["v"], post["w"]
        positive = w > 0
        values, weights = v[positive], w[positive]
        if bounds == PRICE_BOUNDS[WEALTHY.name]:
            # The full plot is linear. Keep out-of-view probability separate
            # so it neither piles up at the edge nor inflates the visible bins.
            step = 500_000
            linear_bins = (knee - start) // step
            below, above = values < start, values > knee
            visible = ~(below | above)
            total = weights.sum()
            shown, shown_weights = values[visible], weights[visible]
            bins = np.minimum((shown - start) // step, linear_bins - 1)
            mass = np.bincount(bins.astype(int), weights=shown_weights, minlength=linear_bins)
            plot = dict(start=start, step=step, mass=(mass / total).tolist(),
                        mean=hist["mean"], fixed=True, ticks=list(WEALTHY_TICKS),
                        below=float(weights[below].sum() / total),
                        above=float(weights[above].sum() / total))
            if "point" in hist and start <= hist["point"] <= knee:
                plot["point"] = hist["point"]
            else:
                plot["density"] = display_density(shown, shown_weights, start, knee - start)
            return plot

        # 20 equal-price bins, then five fixed bins covering [knee, infinity).
        # An excess d maps to d / (1 + d / width), with no change in slope
        # at the join. Invert it once here for exact integer hover boundaries.
        linear_bins, tail_bins = 20, 5
        step = (knee - start) // linear_bins
        width = tail_bins * step
        tail = [knee + ceil(width * j / (tail_bins - j)) for j in range(tail_bins)]
        bins = (values - start) // step
        high = values >= knee
        bins[high] = linear_bins + np.searchsorted(tail[1:], values[high], side="right")
        mass = np.bincount(bins.astype(int), weights=weights, minlength=linear_bins + tail_bins)
        plot = dict(start=start, step=step, mass=(mass / mass.sum()).tolist(),
                    mean=hist["mean"], tail=tail, below=0., above=0.)
        if "point" in hist:
            plot["point"] = hist["point"]
        else:
            coords = values.astype(float)
            extra = coords[high] - knee
            coords[high] = knee + extra / (1 + extra / width)
            plot["density"] = display_density(coords, weights, start, knee - start + width)
        return plot

    def remember(self, info, post, retained=(), *, preview=None):
        # A fixed axis only needs the small plots for restorable menu views.
        h = info.get("hist")
        self.plots = [entry for entry in self.plots if entry[0] is h or
                      any(view and view.get("hist") is entry[0] for view in retained)]
        if not h or any(old is h for old, _, _ in self.plots):
            return
        # A read-only screen can have a more specific estimate than the raw
        # sampler. Keep its curve and quantiles together, off the decision path.
        estimate = preview(info, post) if preview else None
        prepared = post.get("_projection")
        if prepared and prepared[0] is h and prepared[1] == self.bounds:
            plot = prepared[2]
        else:
            plot = self.plot(h, post, self.bounds)
        displayed = None
        if estimate is not None:
            displayed = self.plot(estimate["_hist"], estimate, self.bounds)
            displayed["q"] = estimate["q"]
        self.plots.append((h, plot, displayed))

    def project(self, view, *, preview=True):
        h = view.get("hist")
        if not h or not view.get("q"):
            return
        for old, plot, displayed in self.plots:
            if old is h:
                if preview and displayed and not (view.get('partial') or view.get('subsetNote')):
                    plot = displayed
                view["hist"] = dict(h, plot=plot)
                return


def out(mode, title, why, **fields):
    return dict(mode=mode, title=title, reason=why, **fields)


def wait(reason):
    return out("wait", "请稍候", reason)


def valuation_view(
    s, tiles, *, hero, phase, facts, spent, reference, closed, identified, unverified_rare, reveals, box=None
):
    info = dict(
        hero=(ROLES.get(hero) or {}).get("name"),
        visible=len(tiles),
        phase=phase,
        q=s["q"] if s else None,
        ess=s["ess"] if s else 0,
        facts=[txt(k) + " " + str(v) for k, v in facts.items()],
        spent=spent,
        reference=reference,
        closed=closed,
    )
    if identified and not s:
        info["unpricedArt"] = identified
    # The observed map is still available when the posterior is pending.
    if tiles:
        from journal import board_view
        info["uiBoard"] = board_view(tiles)
    anchors = [t for t in tiles if t.get("c") and not t.get("w")]
    if anchors:
        info["anchors"] = anchors
    if s:
        if box is not None:
            info["hist"] = box["_hist"]
        else:
            if "_hist" not in s:
                s["_hist"]=distribution(s)
            info["hist"]=s["_hist"]
        if s.get("refined"):
            info["refined"] = s["refined"]
        if s.get("opponents") is not None:
            info["marketInfo"] = s["opponents"].summary()
        if identified:
            info["identified"] = identified
        if s.get("priorInfo"):
            info["priorInfo"] = s["priorInfo"]
        if s.get("joint"):
            info["joint"] = s["joint"]
        if s.get("coarse"):
            info["coarse"] = s["coarse"]
        if s.get("baseQ"):
            info.update(baseQ=s["baseQ"], correction=s["correction"])
        categories = (box or {}).get("completeCategories") or s.get("completeCategories")
        if categories:
            names = "、".join(categories)
            info["gridNote"] = f"已按整类揭示估值（{names}）"
        elif s.get("unconfirmedCategories"):
            info["gridNote"] = "整类揭示未通过核对，当前仅按已见藏品估值"
        elif s.get("randomGrades"):
            info["gridNote"] = f"已按本场记录校准 {s['randomGrades']} 件随机品质"
        if (box or {}).get("layoutApproximation", s.get("layoutApproximation")):
            info["gridNote"] = "连续摆放样本不足 · 当前为分组近似估值"
            info["layoutApproximation"] = True
        if unverified_rare:
            info["gridNote"] = "额外稀有标记未核实，未纳入估价"
        for prop in ("catalogueChecked", "approxCategory"):
            if s.get(prop):
                info[prop] = s[prop]
        info.update(reveals)
        if s.get("regions"):
            patches = [t for t in tiles if t.get("region")]
            info["regions"] = patches
            info["visible"] = str(len(tiles) - len(patches)) + " + 待分"
        if "ordered" in s:
            info["ordered"]=s["ordered"]
            info["venue"]=s["room"]
        if "layouts" in s:
            info["layouts"] = s["layouts"]
        if s.get("cellPrice"):
            proof = s["cellPrice"]
            info["cellPrice"] = proof
            info["venue"] = s["room"]
            unit = f'{proof["unit"]:,.2f}'.rstrip("0").rstrip(".")
            if proof["exact"]:
                text = f'{unit} × {proof["cells"][0]} 格 ≈ {proof["totals"][0]:,} 币'
                if proof["unit"] * proof["cells"][0] == proof["totals"][0]:
                    text = text.replace("≈", "=")
            else:
                text = f'每格 {unit} 币，按本场占格分布估算 · {len(proof["cells"])} 种格数'
            info["unitNote"] = text
            if closed:
                info["skill"] = "已读取 " + "/".join(closed) + " 级轮廓"
            return info
        if s.get("packing"):
            info["packing"] = s["packing"]
        for key in ("minGapItems","tailCalibration"):
            if s.get(key):info[key]=s[key]
        if s.get("scanGap"):
            info["scanGap"] = gap_detail(s)
        if closed:
            summary = []
            for g in closed:
                sub = [t for t in tiles if t.get("q") == g]
                sizes = str(len(sub)) + "件"
                if g in s.get("regions", ()):
                    x = s["source"].n[GRADES.index(g)][s["w"] > 0]
                    a, b = int(x.min()), int(x.max())
                    sizes = (str(a) if a == b else str(a) + "–" + str(b)) + "件"
                summary.append(g + " " + sizes + "/" + str(sum(t["w"] * t["h"] for t in sub)) + "格")
            info["skill"] = " · ".join(summary)
            info["space"] = free_mask(tiles).bit_count()
            info["layouts"] = s["layouts"]
            if closed == "CBA":
                info["tail"] = s.get("tail", 0)
                info["highestGrade"] = highest_breakdown(s)
                info["gradeFact"] = facts.get(8001)
            if "A" not in closed:
                info["aCells"] = quantiles(s["source"].qa[2], s["w"])
                cells = (s["source"].a == 9) & (s["source"].q == 3)
                info["aLarge"] = float(s["w"][cells.any(1)].sum())
    return info
