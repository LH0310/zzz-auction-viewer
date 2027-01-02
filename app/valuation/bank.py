"""Catalogue draws, constraints and joint likelihoods. No bidding policy."""

from collections import OrderedDict
from threading import Lock

import numpy as np
from valuation.venue import venue_data
from game_rules import PUBLIC, NEWCOMER_RULES, WEALTHY, CARDS, CATS, GRADES, ITEMS, proven_highest, grade_signals
from valuation.spatial import Layouts
from .constraints import Plan
from grid_geometry import free_mask, FULL
from .posterior import apply_scan_evidence, clean_tail, gap_estimate, order_weight, quantiles


def matches_top_cell(bank, at, cell, category, axes="v"):
    """One owner must satisfy every marked maximum. Tied maxima are valid."""
    eligible = bank.v > 0
    if category:
        eligible &= bank.c == CATS.index(category) + 1
    for axis in axes:
        values = {"q": bank.q, "a": bank.a, "v": bank.v}[axis]
        eligible &= values == values.max(axis=1, keepdims=True)
    row, col = np.nonzero(eligible)
    start = at[row, col].astype(int)
    wh = np.array([item[2:4] for item in ITEMS])[bank.ids[row, col]]
    dx = cell % 12 - start % 12
    dy = cell // 12 - start // 12
    hit = (start >= 0) & (dx >= 0) & (dy >= 0) & (dx < wh[:, 0]) & (dy < wh[:, 1])
    return np.bincount(row[hit], minlength=len(at)) > 0


class ProposalCache:
    """One live match, shared by its reader and background worker only."""

    def __init__(self, limit=24 * 1024 * 1024):
        self.limit = limit
        self.entries = OrderedDict()
        self.lock = Lock()
        self.used = self.hits = 0

    def sample(self, layout, tiles, closed, facts, n, proposal, seed):
        # These facts affect Plan.condition and the final likelihood only.
        # Keep every other fact (including future, unknown types) in the key.
        constraints = tuple(sorted((k, v) for k, v in facts.items()
                                   if not (8306 <= k <= 8311 or 8509 <= k <= 8514
                                           or k in (8106, 8401))))
        geometry = tuple(tuple(sorted(t.items())) for t in tiles)
        # Two size means can change the grade proposal in the presence of
        # a category. Conversely the sparse six-cell proposal is only for
        # its standalone case. Reuse geometry only within the same route.
        solo_six = 8519 in facts and not facts.keys() - {8001, 8519}
        plan = Plan(facts)
        key = (layout, geometry, closed, constraints, proposal["confirmed"], n, seed,
               solo_six, plan.crossed, proposal.get("quality",False), proposal.get("physical",False), bool(tiles or facts))
        with self.lock:
            saved = self.entries.get(key)
            if saved is not None:
                self.entries.move_to_end(key)
                self.hits += 1
        if saved is None:
            arrays = layout.sample(tiles, closed, facts, n=n, proposal=proposal, seed=seed)
            size = sum(a.nbytes for a in arrays)
            if size <= self.limit:
                saved = size, proposal.copy(), tuple(a.copy() for a in arrays)
                with self.lock:
                    if key not in self.entries:
                        while self.used + size > self.limit or len(self.entries) >= 12:
                            self.used -= self.entries.popitem(last=False)[1][0]
                        self.entries[key] = saved
                        self.used += size
            return arrays
        _, metadata, arrays = saved
        proposal.update(metadata)
        # Conditioning mutates weights. Callers may also modify ids or positions.
        return tuple(a.copy() for a in arrays)


class Bank:
    def __getattr__(self, key):
        # GPU totals need no dense item matrices. Materialize only requested columns.
        if key in ("q","c","a","v") and "_packed_ids" in self.__dict__:
            from .gpu_board import LOOKUP
            value = LOOKUP[("q","c","a","v").index(key)][self._packed_ids]
            setattr(self,key,value)
            return value
        raise AttributeError(key)

    def __init__(self, ids=None, *, room=PUBLIC.name):
        self.room = room
        if ids is None:
            profiles, freq, occupancy, population, ids = venue_data(room)
            self.layout = Layouts(ITEMS, profiles=profiles, freq=freq, occupancy=occupancy)
            self.layout.full_counts = room != PUBLIC.name
            self.layout.wide = room == WEALTHY.name
            self.set_proxies()
            if ids is None:
                # The aggregate sample is not a list of reconstructed items.
                self.proxies = {}
                self.total = population
                return
        self.ids = ids
        from . import accelerator as acc
        from .gpu_board import LOOKUP
        from .kernels import summarize
        summary = None
        if acc._client is not None and isinstance(ids, np.ndarray):
            summary = acc._client.summarize(ids)
        if summary is not None:
            self._packed_ids = np.array(ids, dtype=np.uint16, copy=True, order="C")
        else:
            self.q, self.c, self.a, self.v = (col[ids] for col in LOOKUP)
            summary = summarize(self.q, self.a, self.v)
        if summary is not None:
            self.total, self.area = summary[:2]
            self.qa, self.n = summary[2:7], summary[7:]
        else:
            self.total = self.v.sum(1)
            self.area = self.a.sum(1)
            self.qa = np.stack([(self.a * (self.q == j)).sum(1) for j in range(1, 6)])
            self.n = np.stack([(self.q == j).sum(1) for j in range(1, 6)])
        self.facts = {}
        self.proxies = {}
        self.selections = {}

    def set_proxies(self, prior=None):
        # A clue shows silhouettes, never the hidden price. Build proxies from
        # the prior catalogue frequencies, separately for coloured and plain outlines.
        self.shape_value = {}
        for grade in (None, *GRADES):
            by_shape = {}
            for idx, (g, cat, wd, ht, price) in enumerate(ITEMS):
                if grade and g != grade:
                    continue
                mass, cost = by_shape.get((wd, ht), (0.0, 0.0))
                freq = self.layout.freq[idx] if prior is None else prior[idx]
                by_shape[wd, ht] = mass + freq, cost + freq * price
            self.shape_value[grade] = np.array(
                [
                    round(by_shape[wd, ht][1] / by_shape[wd, ht][0]) if not grade or g == grade else 0
                    for g, cat, wd, ht, price in ITEMS
                ]
                + [0]
            )

    def selected(self, f):
        # One shared, reproducible uniform draw among tied items in each box.
        # Related cards must describe the same draw for a paired comparison.
        if f not in self.selections:
            by = {14: self.q, 15: self.a, 16: self.v}[f]
            mask = (by == by.max(1)[:, None]) & (self.v > 0)
            n = mask.sum(1)
            draw = np.random.default_rng(38100 + f).random(len(n)) * n
            j = (mask.cumsum(1) > draw[:, None]).argmax(1)
            i = np.arange(len(n))
            idx = self.ids[i, j]
            shape = np.array([row[2] * 10 + row[3] for row in ITEMS] + [0])[idx]
            self.selections[f] = dict(
                grade=self.q[i, j],
                price=self.v[i, j],
                category=self.c[i, j],
                area=self.a[i, j],
                shape=shape,
                item=idx,
            )
        return self.selections[f]

    def signal(self, k):
        if k in self.facts:
            return self.facts[k]
        t = CARDS[k]
        f = t["f"]
        op, a, b = (t["args"] + [0, 0])[:3]
        if f == 8:
            if a in (6, 7):
                x = self.selected(14 if a == 6 else 15)["area" if op == 3 else "price"]
                self.facts[k] = x
                return x
            # Use the existing board summaries without expanding GPU-backed
            # item matrices for a count or area-only clue.
            if op == 6:
                x = self.q.max(1)
            elif op == 7:
                x = self.total / self.area
            elif a == 2 and op in (1, 3):
                x = (self.n if op == 1 else self.qa)[b-1]
            elif a == 1 and op == 1:
                x = self.n.sum(0)
            else:
                if a == 1:
                    sel = self.v > 0
                elif a == 2:
                    sel = self.q == b
                elif a == 3:
                    sel = self.c == b
                elif a == 5:
                    sel = self.a == b
                else:
                    raise KeyError(a)
                if op == 1:
                    x = sel.sum(1)
                elif op == 3:
                    x = (self.a * sel).sum(1)
                else:
                    x = (self.v * sel).sum(1)
                    if op == 5:
                        x = x / np.maximum(sel.sum(1), 1)
        elif f == 1:
            x = self.n.T @ np.array([1, 2, 20, 500, 2000]) if op == 2 else self.area
        elif f == 3:
            x = self.qa[a - 1]
        elif f == 7:
            x = (self.a * (self.c == a)).sum(1)  # Area is one of several inputs in category_features.
        elif f in [14, 15, 16]:
            obj = self.selected(f)
            g, c, s = obj["grade"], obj["category"], obj["shape"]
            x = {
                1: s,
                2: g,
                3: g * 100 + s,
                4: obj["item"],
                5: c,
                6: s * 10 + c,
                7: g * 1000 + s * 10 + c,
                8: g * 10 + c,
            }[op]
        else:
            idx = np.arange(len(self.total))
            rng = np.random.default_rng(k)
            valid = (self.v > 0).sum(1)
            j = (rng.random((len(idx), max(1, a))) * valid[:, None]).astype(int)
            x = {
                1: self.a,
                2: self.q,
                4: self.v,
                5: self.c,
                6: self.a * 10 + self.c,
                3: self.q * 20 + self.a,
                7: self.q * 200 + self.a * 10 + self.c,
                8: self.q * 10 + self.c,
            }.get(op, self.q)[idx[:, None], j].sum(1)
        self.facts[k] = x
        return x

    def category_features(self, p, cat):
        """Only the silhouettes, prior grade reveals and category are observable.
        Hidden grade and price never enter the feature for an unresolved cell."""
        bank = p["source"]
        closed = p["closed"]
        idx, j = np.where(bank.c == cat)
        grade = np.zeros(len(idx), int)
        for g in closed:
            n = GRADES.index(g) + 1
            grade[bank.q[idx, j] == n] = n
        if "at" in p and p.get("known_grades"):
            pos = p["at"][idx, j]
            for start, code in p["known_grades"].items():
                grade[pos == start] = code
        shapes = np.array([w * 10 + h for g, c, w, h, price in ITEMS] + [0])[bank.ids[idx, j]]
        table = np.zeros((6, 100))
        freq = np.zeros_like(table)
        for n, (g, c, w, h, price) in enumerate(ITEMS):
            if c != CATS[cat - 1]:
                continue
            for code in [GRADES.index(g) + 1] if g in closed else [0, GRADES.index(g) + 1]:
                table[code, w * 10 + h] += self.layout.freq[n] * price
                freq[code, w * 10 + h] += self.layout.freq[n]
        means = table / np.maximum(1.0e-8, freq)
        approx = means[grade, shapes]

        def aggregate(x):
            return np.bincount(idx, weights=x, minlength=len(p["w"]))

        known = grade != 0
        base = np.zeros(len(idx))
        for n, g in enumerate(GRADES, 1):
            mask = grade == n
            base[mask] = self.shape_value[g][bank.ids[idx[mask], j[mask]]]
        # Correct the estimate of known objects, and value newly disclosed
        # shapes using only the still-possible grades for those cells.
        return (
            aggregate(approx - base),
            aggregate(approx * ~known),
            aggregate(approx),
            aggregate(np.ones_like(idx)),
            aggregate(~known),
        )

    def estimate(self, tiles, facts, closed="", weights=None, *, samples=224, confirmed=None, seed=259831, quality=False):
        # Under an observed category total, very few draws may survive a
        # simultaneous grade-area equality. Independent small proposals
        # diversify layouts within the same worker budget.
        if (getattr(self,"category_counts",()) and not closed and not quality
                and weights is None and hasattr(self,"layout") and samples>=896
                and not any(t.get("region") for t in tiles)
                and any(8102<=k<=8105 for k in facts)
                and all(k==8001 or 8102<=k<=8105 or 8509<=k<=8514 for k in facts)):
            return self._category_batches(tiles, facts, samples, confirmed, seed)
        # A price constraint changes the conditional draws, not the physical
        # box prior. In particular a known last-row tile rules out short boxes.
        if (weights is None and hasattr(self, "layout") and self.room == WEALTHY.name
                and not closed and tiles and not quality and len(facts) >= 2):
            plan = Plan(facts)
            from .group_search import cross_area
            cross = (cross_area(plan)
                     and not any(t.get("region") or t.get("topCell") is not None for t in tiles))
            if cross or (plan.scopes and any(scope.mean is not None for scope in plan.scopes)
                    and not set(facts) - set(plan.prices) - set(range(8201,8207))):
                from .service import supported
                from .work import checkpoint
                # With mostly unknown footprints, structural proposals must
                # guess many memberships before seeing any price likelihood.
                # Prefer the spatial prior on well-observed boards.
                sig = getattr(self, "stream_signature", None)
                frozen = (sig and len(sig) >= 2 and sig[0] in ("joint-groups", "E/joint-groups")
                          and sig[1] is False)
                first = cross and (frozen or sum(not t.get("w") for t in tiles) * 2 > len(tiles))
                grouped = first or (frozen and len(plan.category) >= 2 and len(facts) < 6
                                    and not any(t.get("region") for t in tiles))
                primary = None
                exhausted = None
                if not grouped:
                    from .ordered import PartitionLimit, SearchExhausted
                    try:
                        primary = self._estimate(tiles, facts, closed, weights, samples, confirmed, seed, quality)
                    except PartitionLimit:
                        raise
                    except SearchExhausted as exc:
                        # A spatial search miss can still have a valid grouped solution.
                        exhausted = exc
                    if supported(primary):
                        return primary
                # Sparse means can exhaust all physical proposals. Permit a
                # separate approximate result, never mixed with ordered draws.
                checkpoint()
                backup = self._estimate(tiles, facts, closed, weights, samples, confirmed, seed, quality, groups=True)
                if supported(backup):
                    backup["layoutApproximation"] = True
                    return backup
                if exhausted is not None:
                    raise exhausted
                if first:
                    checkpoint()
                    return self._estimate(tiles, facts, closed, weights, samples, confirmed, seed, quality)
                return primary
        return self._estimate(tiles, facts, closed, weights, samples, confirmed, seed, quality)

    def _category_batches(self, tiles, facts, samples, confirmed, seed):
        from .ordered import SearchExhausted
        from .work import checkpoint
        parts = []
        groups = min(5, samples//180)
        for j in range(groups):
            checkpoint()
            try:
                part = self._estimate(tiles, facts, "", None, samples//groups + int(j<samples%groups),
                                      confirmed, seed + 17239*j, False)
            except SearchExhausted:
                continue
            if part is not None:
                if "logEvidence" in part or part.get("gradeGuide") or part.get("sizeGuide"):
                    return part
                parts.append(part)
        if not parts:
            return None
        cols = max(p["at"].shape[1] for p in parts)
        def join(arrays, fill):
            return np.concatenate([np.pad(a, ((0,0),(0,cols-a.shape[1])),
                                      constant_values=fill) for a in arrays])
        source = Bank(join([p["source"].ids for p in parts],len(ITEMS)), room=self.room)
        weights = np.concatenate([p["w"] for p in parts])/len(parts)
        layouts = weights.reshape(-1,12).sum(1)
        return dict(parts[0],source=source,at=join([p["at"] for p in parts],-1),
                    w=weights,v=source.total,q=quantiles(source.total,weights,(.1,.25,.5,.9)),
                    layouts=round(1/(layouts@layouts)),ess=round(1/(weights@weights)))

    def _estimate(self, tiles, facts, closed, weights, samples, confirmed, seed, quality, *, groups=False):
        # Low-level conditioning for a catalogue batch. Application and
        # research callers use Evidence.estimate, including reliability,
        # room calibration and any information visible at this point.
        if weights is None and hasattr(self, "layout"):
            # Without any assessment of a reported closed grade, the raw
            # scanner can still diagnose a missing rectangle. Evidence always
            # supplies an explicit assessment, even on an open partial board.
            physical = confirmed is not None or not closed
            proposal = {"confirmed": bool(confirmed), "quality": quality, "physical": physical}
            cache = getattr(self, "proposal_cache", None)
            plan = Plan(facts, retry_memberships=getattr(self, "retry_memberships", False))
            joint = None
            method = "joint-catalogue"
            if not groups and self.room == WEALTHY.name and not closed and len(facts) == 6 and getattr(self.layout, "category_known", ()):
                from .joint_search import propose
                joint = propose(self.layout, tiles, plan, seed, samples)
            if (not groups and not closed and len(facts)>=8 and self.room==WEALTHY.name
                    and getattr(self,"integer_bid",False) and not quality):
                from .integer_groups import proposal as integer_proposal
                joint=integer_proposal(self.layout,tiles,plan)
                method="integer-groups"
            if groups:
                from .group_search import propose
                joint = propose(self.layout, tiles, plan, seed, samples)
                if joint is None:
                    return None
                method = "joint-groups"
            if joint is not None:
                ids, weight, at = joint
            elif cache is None:
                ids, weight, at = self.layout.sample(tiles, closed, facts, n=samples, proposal=proposal, seed=seed)
            else:
                ids, weight, at = cache.sample(self.layout, tiles, closed, facts, samples, proposal, seed)
            if proposal.get("neutral"):
                from .neutral import price_budget
                ids,weight,at=price_budget((ids,weight,at),plan,samples,seed)
            bank = Bank(ids,room=self.room)
            regions = {t["q"] for t in tiles if t.get("region")}
            tail = 0 if regions else clean_tail(tiles, closed)
            if not proposal.get("ordered") and tail and 8001 not in facts and 8201 not in facts:
                unseen = bank.n.sum(0) - len(tiles)
                # Do not discount S/Z if a positive S/Z clue already requires them.
                if unseen.min() == 0:
                    for k in np.unique(unseen):
                        if k:
                            weight[unseen == k] *= order_weight(len(tiles), int(k))
            if 8002 in facts:
                from .cell_price import amounts
                table,_=amounts(tiles,facts,closed)
                weight *= np.isin(bank.area,list(table))
                if not weight.any():return None
            if joint is not None:
                conditioned = bank
            else:
                conditioned,method=plan.condition(bank,self.layout,at,tiles,weight,seed,prepaid=proposal.get("prepaid"),pilot=proposal.get("pilot"))
            if not weight.any():return None
            if plan.prices:
                # Preserve whole 12-draw layout blocks, including the two
                # packing strata, when removing impossible proposals.
                keep=(weight.reshape(-1,12)>0).any(1)
                if not keep.all():
                    if "split" in proposal:
                        proposal["split"]=int(keep[:proposal["split"]].sum())
                    if "cover" in proposal:
                        split,trust=proposal["cover"]
                        proposal["cover"]=int(keep[:split//12].sum())*12,trust
                    ix=keep.repeat(12)
                    conditioned=Bank(conditioned.ids[ix],room=self.room)
                    weight,at=weight[ix],at[ix]
            if (self.room == NEWCOMER_RULES.name and closed == "CB" and proposal.get("ordered")
                    and not any("topCell" in t or ("itemId" in t and ITEMS[t["itemId"]][0] == "A")
                                for t in tiles)
                    and plan.independent_high(tiles)
                    and (plan.category or any(8202 <= k <= 8206 for k in facts))
                    and all(k == 8001 or k in plan.category or 8202 <= k <= 8206 for k in facts)):
                from .premium import draw
                ids, weight = draw(conditioned.ids, weight, plan, seed)
                conditioned = Bank(ids, room=self.room)
            draws = 0
            pressure = getattr(self, "pressure", None)
            if (pressure and pressure["room"] == self.room and proposal.get("ordered")
                    and getattr(self, "pressure_redraw", True)
                    and not getattr(self.layout, "complete_categories", None)):
                from .pressure import redraw

                sampled, draws = redraw(pressure, conditioned.ids, at, tiles, facts, seed)
                if draws:
                    conditioned = Bank(sampled, room=self.room)
            for category,count in getattr(self,"category_counts",()):
                weight *= (conditioned.c == CATS.index(category)+1).sum(axis=1) == count
            post = conditioned.evaluate(
                tiles, plan, weight, log_partition=proposal.get("logPartition"),
                closed=closed, categories=getattr(self.layout,"complete_categories",()), at=at,
            )
            if post and draws:
                post["pressureDraws"] = draws
            if post:plan.describe(post,method)
            if post and "gradeGuide" in proposal:
                post["gradeGuide"]=proposal["gradeGuide"]
            if post and "sizeGuide" in proposal:
                post["sizeGuide"]=proposal["sizeGuide"]
            if post:
                post.update(
                    closed=closed,
                    at=at,
                    tail=tail,
                    regions=regions,
                    visible_positions=[
                        t["x"] + 12 * t["y"] for t in tiles if t.get("w") and not t.get("region")
                    ],
                )
                post["known_categories"] = [t["x"] + 12*t["y"] for t in tiles
                    if t.get("c") and t.get("w") and not t.get("region")]
                post["known_items"] = [t["x"] + 12*t["y"] for t in tiles if "itemId" in t]
                post["known_grades"] = {
                    t["x"] + 12 * t["y"]: GRADES.index(t["q"]) + 1
                    for t in tiles
                    if t.get("q") and t.get("w") and not t.get("region")
                }
                post["room"]=self.room
                post["ordered"]=bool(proposal.get("ordered"))
                if post["ordered"]:
                    # The shortest sampled path can still include a suffix,
                    # a visible marker or a missed shorter decomposition.
                    # Report only a proved bound for actual interior holes.
                    from .order import lower_bound
                    post["minGapItems"]=lower_bound(tiles,closed,facts) or 0
                    post["orderedWeight"]=1.0
                    mask=FULL^free_mask(tiles)
                    inner=mask.bit_length()-mask.bit_count()
                    if closed=="CBA" and inner:
                        post["scanGap"]=dict(inner=inner,tail=120-mask.bit_length(),forced=inner,
                            mix=1.,guided=True,innerCovered=1.)
                        post["scanHits"]=np.ones(len(post["w"]),bool)
                elif closed == "CBA" and not regions:
                    apply_scan_evidence(post, tiles, proposal.get("cover"))
                if "split" in proposal:
                    # Two hypotheses for the same observations. A guided
                    # draw always satisfies the A-area clue, so raw sample
                    # counts would overwhelm the ordinary alternative.
                    split = proposal["split"] * 12
                    w = post["w"]
                    strict = w[split:].sum()
                    loose = w[:split].sum()
                    if strict > 0 and loose > 0:
                        w[split:] *= 0.8 / strict
                        w[:split] *= 0.2 / loose
                        w /= w.sum()
                        post["q"] = quantiles(post["v"], w, (0.1, 0.25, 0.5, 0.9))
                        post["ess"] = round(1 / float(w @ w))
                    post["orderedWeight"] = round(float(w[split:].sum()), 3)
                # Twelve price draws share each layout. Count effective layouts separately.
                mass = post["w"].reshape(-1, 12).sum(1)
                post["layouts"] = int(round(1 / np.dot(mass, mass)))
                if (self.room==WEALTHY.name and not facts and closed in ("","C","CB","CBA")
                    and all(t.get("q") and t["q"] in closed and t.get("w") and not t.get("c")
                            and "itemId" not in t and not t.get("region") for t in tiles)):
                    from .wide import calibrate
                    calibrate(post,tiles,closed)
                if closed == "CB":
                    post["packing"] = gap_estimate(tiles, post, facts)
            if post and hasattr(self, "item_log_ratio"):
                from valuation.posterior import reweight

                reweight(self, post)
                if closed == "CB":
                    post["packing"] = gap_estimate(tiles, post, facts)
            return post
        if getattr(self,"category_counts",()):
            weights = np.ones(len(self.total)) if weights is None else weights.copy()
            for category,count in self.category_counts:
                weights *= (self.c == CATS.index(category)+1).sum(axis=1) == count
        return self.evaluate(tiles, Plan(facts), weights, closed=closed)

    def evaluate(self, tiles, plan, weights=None, *, log_partition=None, closed="", categories=(), at=None):
        facts=plan.facts
        valid = np.ones(len(self.total), bool)
        w = np.ones(len(valid)) if weights is None else weights.copy()
        floor = 0
        counts = np.zeros(5, int)
        areas = counts.copy()
        known = 0
        for t in tiles:
            choices = [
                x[-1]
                for x in ITEMS
                if (not t.get("q") or x[0] == t["q"])
                and (not t.get("c") or x[1] == t["c"])
                and (not t.get("w") or (x[2], x[3]) == (t["w"], t["h"]))
            ]
            if "itemId" in t:
                choices = [ITEMS[t["itemId"]][-1]]
            if not choices:
                continue
            floor += min(choices)
            area = t.get("w", 1) * t.get("h", 1)
            known += area
            if t.get("q"):
                index = GRADES.index(t["q"])
                counts[index] += 1
                areas[index] += area
        valid &= (
            (self.n >= counts[:, None]).all(0) & (self.qa >= areas[:, None]).all(0) & (self.area >= known)
        )
        v = self.total.copy()
        # Final verification is the same for all proposals, including a
        # fixed externally supplied bank. No synthetic price substitutions.
        w *= plan.final_weights(self, tiles, closed=closed, categories=categories, at=at)
        floor=max([floor]+[facts[k] for k in (8401,8402) if k in facts])
        valid &= v >= floor
        w *= valid
        valid_mass = float(w.sum())
        if valid_mass <= 0:
            return None
        w /= valid_mass
        ix = v.argsort()
        cdf = w[ix].cumsum()
        quant = [int(v[ix[np.searchsorted(cdf, q)]]) for q in (0.1, 0.25, 0.5, 0.9)]
        result = dict(
            q=quant,
            floor=int(floor),
            ess=int(round(1 / np.sum(w * w))),
            v=v,
            w=w,
            known=len(tiles),
            source=self,
            closed="",
            seen=set(facts),
            provenHighest=proven_highest(facts, tiles),
            sPresent=any(t.get("q") == "S" for t in tiles)
                     or any(v > 0 for v in grade_signals(facts, GRADES.index("S"))),
        )
        if log_partition is not None:
            # Each layout has twelve price replicas. Include hard rejections
            # in its mass, before the learned within-batch calibration.
            z = log_partition + np.log(valid_mass / 12)
            if np.isfinite(z):
                result["logEvidence"] = float(z)
        if weights is None and hasattr(self, "item_log_ratio"):
            from valuation.posterior import reweight

            reweight(self, result)
        return result
