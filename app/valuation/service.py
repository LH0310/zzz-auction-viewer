"""A pricing request contains only evidence visible at the current stage."""

from dataclasses import dataclass, replace

from game_rules import CARDS, CATS, GRADES, PUBLIC, proven_highest
from selection_evidence import Reveal, complete_groups, grade_sample

from valuation.calibrate import adjust, price_prior, pooled_price

from .posterior import gap_estimate


def represented(k, seen, reader=None):
    # A displayed mean may be compiled into its equivalent count and sum.
    if k in seen or (k in (8502,8503,8504) and k-298 in seen and k-199 in seen):
        return True
    # A rewrite can remove any individual card. Only acknowledge a rewritten
    # input if the posterior covers the *entire* matching canonical request.
    key = getattr(reader, "key", None)
    return bool(key and len(key)>2 and k in reader.facts
                and all(i in seen for i,_ in key[2])
                and canonical_facts(reader.facts, reader.tiles, key[0], Evidence.reveal_from_key(key))==key[2])


# Subtotal IDs and mean IDs use different catalogue orders.
_CATEGORY_MEANS = {CARDS[k]["args"][2]: k for k in range(8509,8515)}
CATEGORY_PRICES = {
    CATS[axis-1]: (k, _CATEGORY_MEANS[axis])
    for k in range(8306,8312) for axis in (CARDS[k]["args"][2],)
}


def _compile_categories(result, tiles, reveal):
    """A verified cardinality makes a mean and its subtotal interchangeable.

    Preserve the mean proposal and its specialized recovery. Never extrapolate
    from a few visible markers or a role hypothesis that may be dropped later.
    """
    from .constraints import Scope

    sizes = dict(reveal.counts)
    for c in reveal.explicit:
        if c not in reveal.categories:
            continue
        n = sum(t.get("c")==c for t in tiles)
        if sizes.setdefault(c, n) != n:
            sizes[c] = None
    for c,n in sizes.items():
        if c not in CATEGORY_PRICES or not n or not 1 <= n <= 120:
            continue
        total, mean = CATEGORY_PRICES[c]
        if total not in result:
            continue
        value = result[total]
        scope = Scope(3, CARDS[mean]["args"][2], total=value,
                      mean=result.get(mean, round(value/n,2)))
        if scope.goal(n) is not None:
            result[mean] = round(value/n,2)
            del result[total]


def canonical_facts(facts, tiles, closed="", reveal=Reveal()):
    """Compile equivalent evidence once for pricing, cache and live receipts.

    Keep explicit conflicts for the solver. Only proven absences may remove a
    constraint, never a sample or an unlabelled/partial rectangle.
    """
    if not facts:
        return ()
    result = dict(facts)
    if reveal.counts or reveal.explicit:
        _compile_categories(result, tiles, reveal)
    implicit = {}
    known_grades = closed and all(t.get("q") for t in tiles)
    # Every catalogue item has positive area and price. A zero subtotal,
    # mean or area therefore has the same support as a zero count.
    for i, grade in enumerate(GRADES):
        area, count, total = 8101+i, 8202+i, 8301+i
        if grade in closed and known_grades and all(
            t.get("w") and t.get("h") and not t.get("dashed") and not t.get("region")
            for t in tiles if t["q"]==grade
        ):
            implicit[count] = sum(t.get("q")==grade for t in tiles)
        for k in (area, total, 8500+i):
            if result.get(k)==0 and result.setdefault(count, 0)==0:
                del result[k]
        if area not in result:
            continue
        members = [t for t in tiles if t.get("q")==grade]
        if members and all(t.get("w") and t.get("h") and not t.get("region")
                           and not t.get("dashed") for t in members):
            if (sum(t["w"]*t["h"] for t in members)==result[area]
                    and result.get(count, len(members))==len(members)):
                result[count] = len(members)
                del result[area]
    # A highest grade also encodes the absence of every higher grade. Use
    # those counts to solve sums, then keep the single maximum as the proof.
    high = result.get(8001)
    if high in tuple(GRADES):
        for i in range(GRADES.index(high)+1, len(GRADES)):
            implicit.setdefault(8202+i, 0)
    for k, n in implicit.items():
        result.setdefault(k, n)
    # Each iteration consumes a whole-box count or a displayed mean.
    while True:
        if 8201 in result:
            missing = set(range(8202,8207)).difference(result)
            n = result[8201] - sum(result.get(k,0) for k in range(8202,8207))
            if len(missing)==1 and n >= 0:
                result[missing.pop()] = n
                del result[8201]
            elif not missing and not n:
                del result[8201]
        changed = False
        # A, S, Z means and counts determine a unique 50-coin subtotal.
        for i in (2, 3, 4):
            mean, count, total = 8500+i, 8202+i, 8301+i
            if mean not in result:
                continue
            n = result.get(count)
            if n is None and total in result and result[mean] > 0:
                n = round(result[total] / result[mean])
            if not n or not 1 <= n <= 120:
                continue
            value = 50 * round(n * result[mean] / 50)
            if (value > 0 and value == result.get(total, value)
                    and abs(value / n - result[mean]) <= .00501):
                result[count], result[total] = n, value
                del result[mean]
                changed = True
        if not changed:
            break
    # S present + Z absent and highest S must route to the same sampler.
    # Z presence alone already proves the maximum, requiring no extra fact.
    if high is not None or result.get(8206)==0:
        result.pop(8001, None)
        proved = proven_highest(result, tiles)
        if high is None:
            high = proved
        if high is not None and not (high=="Z" and high==proved):
            result[8001] = high
            if high in tuple(GRADES):
                for i in range(GRADES.index(high)+1, len(GRADES)):
                    if result.get(8202+i)==0:
                        del result[8202+i]
    for k,n in implicit.items():
        if result.get(k)==n:
            del result[k]
    return tuple(sorted(result.items()))


@dataclass(frozen=True)
class Evidence:
    closed: str
    tiles: tuple
    facts: tuple
    bias: tuple
    confirmed: bool = False
    reveal: Reveal = Reveal()
    scene: str = ""

    @classmethod
    def capture(cls, closed, tiles, facts, bias, *, confirmed=None, reveal=Reveal(), scene=""):
        # A dashed marker gives the top left, with no observed width or height.
        # Never mutate the caller's snapshots or price it as a 1x1 object.
        tiles = [
            ({k: v for k, v in t.items() if k not in ("w", "h")} if t.get("dashed") else t)
            for t in tiles
        ]
        confirmed = confirmed is not False and confirmed_grid(closed, tiles)
        # Quality coverage supersedes a role-selection heuristic only.
        # A purchased category remains complete across all skill transitions.
        if closed:
            reveal = reveal._replace(categories=reveal.explicit,random_grades=False)
        if reveal.categories:
            groups = complete_groups(tiles)
            explicit = tuple(c for c in reveal.explicit if any(t.get("c")==c for t in tiles)
                             and all(((t.get("w") and t.get("h")) or (c in reveal.points and t.get("q"))) and not t.get("region")
                                     for t in tiles if t.get("c")==c))
            cats = set(reveal.categories).intersection(groups).union(explicit)
            reveal = reveal._replace(categories=tuple(sorted(cats)), random_grades=False, explicit=explicit)
        elif reveal.random_grades and not grade_sample(tiles):
            reveal = Reveal()
        return cls(
            closed,
            tuple(tuple(t.items()) for t in tiles),
            canonical_facts(facts, tiles, closed, reveal),
            tuple(bias),
            confirmed,
            reveal,
            scene,
        )

    @property
    def key(self):
        # A won card retires the menu, not a still-identical lot posterior.
        # Receipt metadata stays on the request for the live audit.
        stage = "1/lot" if self.scene == "1/won" else self.scene
        return (
            self.closed,
            tuple(tuple(sorted(t)) for t in self.tiles),
            tuple(sorted(self.facts)),
            self.bias,
            self.confirmed,
        ) + ((self.reveal,) if self.scene or self.reveal != Reveal() else ()) + (
            (stage,) if stage else ()
        )

    @staticmethod
    def recorded(state):
        return dict(reveal=Reveal.recorded(state))

    @staticmethod
    def reveal_from_key(key):
        return Reveal(*key[5]) if len(key) > 5 else Reveal()

    @staticmethod
    def scene_from_key(key):
        return key[6] if len(key) > 6 else ""

    def estimate(self, bank, values, opponents, samples=224, *, seed=259831, recover=True, for_pool=False):
        post = self.raw_estimate(bank, values, opponents, samples, seed=seed, recover=recover)
        empirical = getattr(bank, "empirical_prior", None)
        def apply_weights(raw):
            if not supported(raw) or raw.get("cellPrice"):
                return raw
            # Only frozen wealthy stream jobs may take this shortcut. The
            # later models cannot restore price_prior. Leave the rejection
            # visible to Routes, without evaluating three unused models.
            sig = getattr(bank, "stream_signature", None)
            if (empirical is not None and pooled_price.get() and sig and sig[-1]
                    and not raw.get("priorInfo") and (self.closed or self.tiles or self.facts)):
                return raw
            current = empirical.condition(raw, self) if empirical is not None else raw
            if hasattr(bank, "hybrid_rows"):
                from shadow import live_estimate
                current = live_estimate(bank, current, self)
            if getattr(bank, "box_law", None):
                from .box_law import condition
                current = condition(bank, current, self)
            layers = current.pop("_temperatureLayers", None)
            if layers is not None:
                from .box_law import temperature
                current = temperature(current, self, layers)
            pressure = getattr(bank, "pressure", None)
            if pressure and pressure["room"] == bank.room:
                from .pressure import condition
                current = condition(pressure, current, self)
            return current

        if empirical is not None:
            if not (self.closed or self.tiles or self.facts or self.reveal.counts):
                # Historical gross has no item identities. Keep the joint
                # solver draws separate for menus and future-skill scenarios.
                result = empirical.opening()
                result.update(opponents=opponents, floor=0, closed="", seen=set())
                if supported(post):
                    result["openingDraws"] = apply_weights(post)
                return result
        current = apply_weights(post)
        if current and self.reveal.counts and not current.get("cellPrice"):
            current["categoryCounts"] = self.reveal.counts
        if self.scene and not for_pool:
            from .scene_live import apply
            return apply(bank, current, self)
        return current

    def raw_estimate(self, bank, values, opponents, samples=224, *, seed=259831, recover=True):
        # A closed category inferred from the skill is a hypothesis about
        # selection, unlike a directly read subtotal. Try it on isolated layouts.
        # If unsupported, preserve every actual price, label and footprint.
        if self.reveal.counts:
            from copy import copy
            bank = copy(bank)
            bank.category_counts = self.reveal.counts
        cats = self.reveal.categories
        if not (cats and hasattr(bank, "layout") and
                (bank.room != PUBLIC.name or self.reveal.explicit)):
            return self._estimate(bank, values, opponents, samples, seed, recover)
        from .disclosure import restrict
        from .conditioned import Budget

        tiles = [dict(t) for t in self.tiles]
        graded = all(t.get("q") for t in tiles if t.get("c") in cats)
        for weighted in ((True, False) if graded else (False,)):
            restricted = restrict(bank, tiles, cats, weighted)
            try:
                post = self._estimate(restricted, values, opponents, samples, seed, False)
            except (Budget, ValueError):
                continue
            if supported(post):
                if post.get("solver") != "unit-price":
                    post.update(completeCategories=cats, categoryWeighted=weighted)
                return post
        if self.reveal.explicit:
            # Never drop an explicit category to rescue a role hypothesis.
            if cats != self.reveal.explicit:
                strict = self.reveal._replace(categories=self.reveal.explicit, random_grades=False)
                return replace(self, reveal=strict).raw_estimate(
                    bank, values, opponents, samples, seed=seed, recover=recover)
            return None
        plain = self._estimate(bank, values, opponents, samples, seed, recover)
        if plain:
            plain["unconfirmedCategories"] = cats
        return plain

    def _estimate(self, bank, values, opponents, samples, seed, recover):
        # The fast confirmed path can exhaust its DP or return too few
        # independent layouts. Change the proposal only, never the evidence,
        # the ESS gate, or the outer cancellation deadline.
        if not (
            self.confirmed
            and self.closed in ("CB", "CBA")
            and getattr(bank, "room", PUBLIC.name) != PUBLIC.name
            and hasattr(bank, "layout")
        ):
            return self._solve(bank, values, opponents, samples, seed, recover)
        from .ordered import SearchExhausted
        from .work import checkpoint

        failure = None
        primary = None
        try:
            primary = self._solve(bank, values, opponents, samples, seed, recover)
        except SearchExhausted as error:
            failure = error
        # Even a short first pass can exhaust a deterministic search.
        # Retry that failure at the same budget. Keep cheap low-ESS polling
        # unchanged when neither a stream worker nor a recovery was requested.
        if failure is None and not (recover or getattr(bank, "stream_retry", False)):
            return primary
        if supported(primary):
            return primary
        checkpoint()
        try:
            alternative = replace(self, confirmed=False)._solve(
                bank, values, opponents, samples, seed, recover
            )
        except ValueError:
            alternative = None
        if supported(alternative) and alternative.get("ordered"):
            from .layout_check import packed
            if packed(alternative):
                return dict(alternative, layoutRecovery=str(failure) if failure else "low_support")
        if failure is not None:
            raise failure
        return primary

    def _solve(self, bank, values, opponents, samples, seed, recover):
        from .cell_price import amounts, marginal

        numeric = None
        facts = dict(self.facts)
        if 8002 in facts and hasattr(bank, "layout"):
            support = amounts([dict(t) for t in self.tiles], facts, self.closed)
            numeric = marginal(bank, facts, support, opponents, self.closed)
            # A singleton is an algebraic result. It doesn't need a
            # simulated invoice or a minimum number of sampled layouts.
            if numeric["cellPrice"]["exact"]:
                return numeric
        # Never give a solver or background worker the mutable live board.
        def solve(size, **options):
            if self.reveal.random_grades:
                options["random_grades"] = True
            return compute(
                bank,
                [dict(t) for t in self.tiles],
                dict(self.facts),
                self.closed,
                self.bias,
                values,
                opponents,
                n=size,
                confirmed=self.confirmed,
                seed=seed,
                **options,
            )

        # Keep a previously validated fallback budget for sparse standalone
        # six-cell means if the first joint solve provides too few worlds.
        fallback = size = samples
        if samples == 224 and 8519 in facts and self.tiles and hasattr(bank, "layout"):
            from .spatial import six_guide
            counts = six_guide(bank.layout.items, facts, self.closed)
            if counts and all(dict(t).get("w") for t in self.tiles):
                # Visible six-cell rectangles no longer need to be generated.
                fixed = sum(t.get("w", 0)*t.get("h", 0) == 6 for t in map(dict, self.tiles)
                            if not t.get("region"))
                fallback = 1344 if fixed >= 3 else 2688
        # A size equality and unknown category membership can intersect.
        # On an open board, one intermediate pass avoids paying separately
        # for the preview and the full recovery. Keep explicit replay budgets.
        if size == 224 and not self.closed and self.tiles and numeric is None:
            from .constraints import Plan

            scopes = Plan(facts).scopes
            if any(s.axis == 5 and s.mean for s in scopes) and any(
                s.axis == 3 for s in scopes
            ):
                size = 640
            elif facts.keys() & {8102, 8103, 8104, 8105} and scopes and all(
                s.axis == 3 and s.mean for s in scopes
            ):
                # An active grade area reduces the number of complete
                # geometries available for each category. For multiple
                # means go directly to the existing recovery budget once.
                size = size + size // 2 if len(scopes) == 1 else 896
        from .ordered import PartitionLimit, SearchExhausted
        try:
            first = solve(size)
        except PartitionLimit:
            raise
        except SearchExhausted:
            # Standalone readers have no concurrent seeds to rescue them.
            # Confirmed boards already have a separate packed recovery.
            if not recover or self.confirmed or samples != 224:
                raise
            from .work import checkpoint
            checkpoint()
            return solve(max(896, fallback))
        if fallback > size and not supported(first):
            size = fallback
            first = solve(size)
        if first and size != samples:
            first["initialBudget"] = size
        if numeric is not None and not supported(first):
            return numeric
        # Live non-bid stages use the same recovery pass off the UI thread.
        # Never increase the odds of an infeasible sample or lower ESS gates.
        marked = any("topCell" in dict(row) for row in self.tiles)
        if recover and samples == 224 and self.tiles and (self.facts or marked) and not supported(first):
            # A confirmed subtotal can carry a grade that is still hidden.
            # Recondition memberships before paying for a larger blind pass.
            if not self.closed and all(dict(t).get("w") and not dict(t).get("region") for t in self.tiles):
                from .constraints import Plan
                scopes = Plan(facts).scopes
                axes = {s.axis for s in scopes}
                mix = axes == {2, 3} and all(s.axis != 3 or s.total is not None for s in scopes)
                pair = axes == {3} and len(scopes)==2 and all(s.mean for s in scopes)
                if (mix or pair) and not facts.keys() & {8102,8103,8104,8105}:
                    from .conditioned import Budget
                    try:
                        # A paired mean allocates only a quarter of the
                        # request to distinct parents. Budget for both.
                        projected = solve(samples * (2 if pair else 1), quality=True)
                    except Budget:
                        projected = None
                    if supported(projected):
                        projected["recoveredFrom"] = first["ess"] if first else 0
                        return projected
            deep = first if size == 896 else solve(3584 if size > 896 else 896)
            if size <= 896 and not supported(deep) and (self.confirmed or marked):
                deep = solve(3584)
            if supported(deep):
                deep["recoveredFrom"] = first["ess"] if first else 0
                return deep
        return first


def confirmed_grid(closed, tiles, disputed=False, audit=None):
    """Observed completeness, not an inference from the number of empty cells."""
    flags = audit or {}
    return bool(
        closed in ("CB", "CBA")
        and tiles
        and not disputed
        and not any(
            flags.get(k)
            for k in (
                "verified_subset",
                "unstable_grid",
                "unverified_rare",
                "deferred_marks",
            )
        )
        and (
            all(
                t.get("w")
                and t.get("h")
                and (t.get("q") or (closed == "CBA" and t.get("c")))
                and not t.get("region")
                and not t.get("dashed")
                for t in tiles
            )
            or (
                closed == "CB"
                and all(any(t.get("q") == g and t.get("w") for t in tiles) for g in closed)
                and all(
                    not t.get("region")
                    and (t.get("w") or t.get("c") or t.get("q"))
                    and (t.get("q") not in tuple(closed) or t.get("w"))
                    for t in tiles
                )
            )
        )
    )


def calibration_bias(phase, round_no, hero, closed, disputed, audit, learned):
    reliable = not disputed and not any(
        audit.get(k) for k in ("unstable_grid", "unverified_rare", "deferred_marks")
    )
    if phase == "bid" and round_no == 4 and hero == 2 and closed == "CBA" and reliable:
        return learned
    return (0, 0.0)


def supported(post):
    if post and post.get("solver") == "unit-price":
        return bool(post["cellPrice"]["cells"])
    return bool(post and post["ess"] >= 10 and post.get("layouts", 100) >= 5)


def compute(
    bank,
    tiles,
    facts,
    closed,
    bias,
    room_values,
    model,
    n=224,
    *,
    confirmed=None,
    seed=259831,
    quality=False,
    random_grades=False,
):
    market_rules = getattr(model, "rules", None)
    if market_rules is not None and market_rules.name != bank.room:
        raise ValueError("场次与估值先验不一致")
    confirmed = confirmed is not False and confirmed_grid(closed, tiles)
    options={"quality":True} if quality else {}
    post = bank.estimate(tiles, facts, closed, samples=n, confirmed=confirmed, seed=seed, **options)
    if not post:
        return
    if random_grades and supported(post) and grade_sample(tiles):
        from .disclosure import random_grade_prior
        random_grade_prior(bank, post, tiles, facts)
    if room_values:
        price_prior(bank, post, room_values, component=pooled_price.get())
        if closed == "CB" and post.get("priorInfo"):
            post["packing"] = gap_estimate(tiles, post, facts)
    if closed in ("CB", "CBA"):
        from .order import adjust_tail, lower_bound

        adjust_tail(post, tiles, facts, getattr(bank, "tail_history", None))
        if post.get("tailCalibration"):
            post["packing"] = gap_estimate(tiles, post, facts)
        minimum = None if post.get("ordered") else lower_bound(tiles, closed, facts)
        if minimum:
            post["minGapItems"] = minimum
    if bias[0] >= 3:
        adjust(post, bias)
    if post.get("gradeGuide"):
        from .quality import effective
        effective(post)
    if model is not None:
        post["opponents"] = model
    return post
