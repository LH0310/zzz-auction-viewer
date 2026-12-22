"""Serialize a pricing result for the overlay. No screen or strategy access."""

import numpy as np
from game_rules import GRADES, ROLES, txt
from grid_geometry import free_mask
from valuation.posterior import distribution, display_density, gap_detail, highest_breakdown, quantiles


class PriceAxis:
    """One viewport per game. Only the displayed plot uses these bounds."""

    def __init__(self):
        self.bounds = None
        self.samples = []
        self.cached_plot = None

    def limits(self, q):
        lo, _, median, hi = q
        # Ignore extrema. Even a near-point estimate needs some room.
        span = max(5000, hi - lo, median * .2)
        pad = span * .60
        if self.bounds is None:
            left, right = max(0, lo - pad), hi + pad
        else:
            left, right = self.bounds
            margin = (right - left) * .06
            if lo < left + margin and left:
                left = max(0, lo - max(pad, 2 * margin))
            if hi >= right - margin:
                right = hi + max(pad, 2 * margin)
            if (left, right) == self.bounds:
                return self.bounds
        # Multiples of 20 keep both tick labels and hover bins integral.
        unit = 20 * 10 ** max(0, int(np.floor(np.log10((right-left)/20))) - 1)
        self.bounds = (int(left // unit) * unit, int(np.ceil(right / unit)) * unit)
        return self.bounds

    @classmethod
    def prepare(cls, post, bounds):
        # The sampler owns this temporary viewport. Only the reader may
        # expand the current game's axis or install a cached plot.
        axis=cls()
        axis.bounds=bounds
        hist=distribution(post)
        info=dict(hist=hist,q=post["q"])
        axis.remember(info,post)
        axis.project(info)
        post["_hist"]=hist
        post["_projection"]=axis.cached_plot

    def remember(self, info, post, retained=()):
        # The reader can restore a prior public/lot view. Keep the original
        # weights for those views only, so a wider axis never needs a re-fit.
        self.samples = [entry for entry in self.samples
                        if any(cached and cached.get('hist') is entry[0] for cached in retained)]
        if info.get('hist'):
            self.samples.append((info['hist'], post['v'], post['w']))
            prepared=post.get("_projection")
            if prepared and prepared[0] is info["hist"] and prepared[1]==self.limits(info["q"]):
                self.cached_plot=prepared

    def project(self, view):
        h = view.get('hist')
        if not h or not view.get('q'):
            return
        samples = next((entry for entry in self.samples if entry[0] is h), None)
        if samples is None:
            return
        start, end = self.limits(view['q'])
        if self.cached_plot and self.cached_plot[0] is h and self.cached_plot[1]==self.bounds:
            view["hist"] = dict(h,plot=self.cached_plot[2])
            return
        _, v, w = samples
        step = (end-start)//20
        inside = (v >= start) & (v < end) & (w > 0)
        values, weights = v[inside], w[inside]
        mass = np.bincount(((values-start)//step).astype(int), weights=weights, minlength=20)
        total = w.sum()
        plot = dict(start=start, step=step, mass=(mass/total).tolist(), mean=h['mean'],
                    below=float(w[v < start].sum()/total), above=float(w[v >= end].sum()/total))
        if 'point' in h:
            plot['point'] = h['point']
        else:
            plot['density'] = display_density(values, weights, start, end-start)
        self.cached_plot = h, self.bounds, plot
        view['hist'] = dict(h, plot=plot)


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
        if s.get("layoutApproximation") or (box or {}).get("layoutApproximation"):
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
