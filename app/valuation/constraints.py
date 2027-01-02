"""Compile numeric observations once. No HUD, venue-specific constants or learned policy.

Layouts are proposals. A slot belongs to one physical object, so conditioning
one sum fixes its shared contributions to later sums. Likelihoods are conditional
on those choices, not independent probabilities of the original observations.
"""

from valuation.work import checkpoint
from dataclasses import dataclass
from collections import defaultdict
from functools import lru_cache
from itertools import accumulate
from bisect import bisect_right

import numpy as np
from game_rules import CARDS, CATS, GRADES, grade_signals, clue_member

# In 50-coin catalogue units. Share one monetary search bound across
# the rolling count forecast, the oriented prefix and the residual solve.
MAX_SUM_UNITS = 400000


@dataclass(frozen=True)
class Scope:
    axis: int
    number: int
    total: float | None = None
    mean: float | None = None

    def includes(self, item):
        return clue_member(self.axis, self.number, item)

    def goal(self, n):
        """Return catalogue units compatible with a displayed two-decimal mean."""
        if not n and (self.total or self.mean):
            return None
        if n and (self.total == 0 or self.mean == 0):
            return None
        amount = self.mean * n if self.mean is not None else self.total
        unit = round(amount / 50)
        if self.total is not None and unit * 50 != self.total:
            return None
        if self.mean is not None and abs(unit * 50 - amount) > 0.00501 * n:
            return None
        return unit


class Plan:
    def __init__(self, facts, *, retry_memberships=False):
        self.retry_memberships = retry_memberships
        self.facts = dict(sorted(facts.items()))
        specs = defaultdict(dict)
        self.prices = []
        self.category = []
        self.axes = []
        for k, value in self.facts.items():
            op, axis, b = (CARDS[k]["args"] + [0])[:3]
            if op not in (2, 5, 7) or axis not in (1, 2, 3, 5):
                continue
            if not np.isfinite(value) or value < 0:
                raise ValueError("数字线索超出范围")
            specs[axis, b]["total" if op == 2 else "mean"] = value
            self.prices.append(k)
            if axis == 3:
                self.category.append(k)
            elif axis != 1:
                self.axes.append(k)
        # First price restricted subsets. Integrate the remaining unknown
        # members of a category before drawing the rest of the box.
        self.scopes = tuple(
            Scope(*k, **v)
            for k, v in sorted(
                specs.items(), key=lambda z: ({2: 0, 5: 1, 3: 2, 1: 3}[z[0][0]], z[0][1])
            )
        )

    @property
    def crossed(self):
        return (
            bool(self.category)
            and all(s.axis in (3, 5) for s in self.scopes)
            and sum(1 for s in self.scopes if s.axis == 5 and s.mean) >= 2
        )

    def likelihood(self, bank, *, final):
        weights = np.ones(len(bank.total))
        for k, amount in self.facts.items():
            op, axis, b = (CARDS[k]["args"] + [0])[:3]
            if k in self.prices:
                if final:
                    signal = bank.signal(k)
                    weights *= np.abs(signal - amount) <= (0.00501 if op in (5, 7) else 0)
                elif axis != 3 and op in (5, 7):
                    n = (
                        bank.area
                        if axis == 1
                        else (bank.q == b).sum(1)
                        if axis == 2
                        else (bank.a == b).sum(1)
                    )
                    weights *= (
                        np.abs(np.rint(n * amount / 50) * 50 - n * amount) <= 0.00501 * n
                    ) & ((n > 0) == (amount > 0))
            elif axis in (6, 7):
                if not final and op == 2:
                    continue
                rank = bank.q if axis == 6 else bank.a
                tied = (rank == rank.max(1)[:, None]) & (bank.v > 0)
                match = (bank.v if op == 2 else bank.a) == amount
                weights *= (tied & match).sum(1) / np.maximum(1, tied.sum(1))
            else:
                if k == 8001:
                    amount = GRADES.index(amount) + 1
                weights *= bank.signal(k) == amount
        return weights

    def independent_high(self, tiles):
        """The maximum implies both presence and an upper bound. A bound alone
        must not turn on a price model calibrated for a hidden highest item.
        """
        high = self.facts.get(8001)
        if not high or any(t.get("q") == high for t in tiles):
            return False
        i = GRADES.index(high)
        return not any(v > 0 for v in grade_signals(self.facts, i))

    def final_weights(self, bank, tiles, *, closed="", categories=(), at=None):
        """Apply hard evidence after the last draw, including unpriced examples.

        A region can split into several objects, so its observed rectangle
        count cannot certify the grade count. Explicit category receipts on
        the other hand are only admitted with individual footprints.
        """
        weights = self.likelihood(bank, final=True)
        if closed:
            for grade in closed:
                members = [t for t in tiles if t.get("q") == grade]
                if not any(t.get("region") for t in members):
                    weights *= bank.n[GRADES.index(grade)] == len(members)
        if categories:
            from .disclosure import category_mask

            weights *= category_mask(categories, bank, tiles)
        if at is not None:
            for t in tiles:
                if "topCell" in t:
                    from .bank import matches_top_cell

                    weights *= matches_top_cell(bank, at, t["topCell"], t.get("c"), t.get("topAxes", "v"))
                if "itemId" in t:
                    weights *= ((at == t["x"] + 12*t["y"]) & (bank.ids == t["itemId"])).any(1)
                elif not t.get("region") and (not t.get("w") or t.get("dashed")):
                    # Recheck after price conditioning and catalogue redraws.
                    hit = at == t["x"] + 12*t["y"]
                    if t.get("q"):
                        hit &= bank.q == GRADES.index(t["q"]) + 1
                    if t.get("c"):
                        hit &= bank.c == CATS.index(t["c"]) + 1
                    weights *= (hit & (bank.v > 0)).any(1)
                elif categories and t.get("c") in categories:
                    code = CATS.index(t["c"]) + 1
                    weights *= ((at == t["x"] + 12*t["y"]) & (bank.c == code)).any(1)
        return weights

    def describe(self, post, method):
        post["solver"] = method
        if self.axes:
            post["joint"] = self.axes
        if self.category:
            post["catalogueChecked"] = self.category
            src = post["source"]
            for k in self.category:
                op, _, b = CARDS[k]["args"]
                if op == 2:
                    post["integratedTotal"] = True
                else:
                    post["integratedMean"] = True
                    counts = (src.c[post["w"] > 0] == b).sum(1)
                    if counts.min() == counts.max():
                        n = int(counts[0])
                        post.setdefault("meanProof", {})[k] = (
                            n,
                            round(n * self.facts[k] / 50) * 50,
                        )

    def condition(self, bank, layout, at, tiles, weights, seed, *, prepaid=None, pilot=None):
        key=next((k for k in (8402,8401) if k in self.facts),None)
        if key is None or pilot is not None or prepaid is not None:
            return self._scope_draws(bank,layout,at,tiles,weights,seed,prepaid,pilot)
        amount = self.facts[key]
        witness,assigned,tied = rank_draw(bank,layout,at,tiles,weights,seed,key,amount)
        conditioned,method=self._scope_draws(witness,layout,at,tiles,weights,seed,None,None,assigned)
        matches=(tied & (conditioned.v==amount)).sum(axis=1)
        if ((matches==0)&(weights>0)).any():
            # Failure of a sampled witness is not a proof about all boxes.
            from .ordered import SearchExhausted
            raise SearchExhausted("综合价格候选未通过核对")
        # Final validation multiplies by matches / ties. The conditional
        # proposal has already selected a witness, so pay sum(p_j) / ties.
        weights/=np.maximum(1,matches)
        return conditioned,method

    def _scope_draws(self,bank,layout,at,tiles,weights,seed,prepaid,pilot,assigned=None):
        if pilot is not None:
            from .coupled import cross
            return cross(self, bank, layout, at, tiles, weights, seed, prepaid, pilot)
        if not self.scopes:
            return bank, "layout"
        valid = self.likelihood(bank, final=False) > 0
        # Price assignments preserve the footprint. Discard impossible
        # maximum-area owners before spending any budget on memberships.
        bounded_area = False
        if self.category:
            from .bank import matches_top_cell
            for tile in tiles:
                if "a" in tile.get("topAxes", "") and "topCell" in tile:
                    bounded_area = True
                    valid &= matches_top_cell(bank, at, tile["topCell"], None, "a")
        weights[~valid] = 0
        if not weights.any():
            return bank, "empty"
        rng = np.random.default_rng(seed)
        ids = bank.ids.copy()
        slots = Slots(layout, tiles)
        if assigned is None:
            assigned = np.zeros_like(ids, bool)
        method = "conditional"
        order = sorted(self.scopes, key=lambda s: s != prepaid)
        if prepaid and prepaid.axis==5 and len(order)==2 and order[-1].axis==3:
            slots.bridge_seed=seed
        for step, scope in enumerate(order):
            if scope.axis == 3 and prepaid and len(order)-step >= 2 and all(s.axis == 3 for s in order[step:]):
                from .categories import joint_draw
                try:
                    ids, ratio = joint_draw(order[step:], slots, ids, at, assigned, weights, rng)
                except Limit:
                    pass
                else:
                    weights *= ratio
                    method = "joint-categories"
                    break
            # With many possible denominators, integrating every unknown
            # category membership for every layout can exhaust the search
            # and discard the entire batch. Condition on the sampled sets
            # first; still sum over ALL legal prices within that set.
            sampled=False
            # After a size pivot, most category sets are sparse and the
            # residual sum already accounts for the overlapping items. A
            # switch to fixed sets at a particular sample size can waste
            # nearly all of the extra draws. Evict the suffix cache instead.
            if not prepaid and scope.axis==3 and scope.mean and len(ids)>=12*128:
                choices = sum(scope.goal(n) is not None for n in range(1,ids.shape[1]+1))
                sampled=choices>=8 and len(ids)//12*choices*scope.mean/50>6_000_000
            try:
                # Try exact elimination first on a manageable query DAG.
                # Failure to fit that working set consumes no random draws.
                signed = scope.axis == 3 and scope.mean and not prepaid and len(ids) <= 12 * 896
                answer = None
                # Preserve successful unmarked proposals. Select the smaller
                # lattice only for a known spatial bottleneck or after a
                # measured dry run on this exact streaming request.
                if ((bounded_area or self.retry_memberships) and sampled
                        and step and step == len(order)-1
                        and all(s.axis == 2 for s in order[:step])):
                    answer = conditioned_memberships(scope, slots, ids, at, assigned, weights, rng, seed)
                elif signed:
                    answer = draw(scope, slots, ids, at, assigned, weights, rng,
                                  centered=True, probe=sampled, sparse=sampled)
                if answer is not None:
                    result, ratio = answer
                else:
                    result, ratio = draw(scope, slots, ids, at, assigned, weights, rng, fixed=sampled)
                    if sampled:
                        method = "sampled-membership"
                        if not ratio.any():
                            result, ratio = draw(scope, slots, ids, at, assigned, weights, rng)
                            method = "conditional"
            except Limit:
                if scope == prepaid:
                    # Unconditional rejection here would charge the marginal
                    # probability of the size a second time. Fail closed.
                    weights[:] = 0.
                    return bank, "pivot-budget"
                # Condition on sampled memberships instead of integrating them.
                # This costs ESS, never relaxes a numeric observation.
                try:
                    result, ratio = draw(scope, slots, ids, at, assigned, weights, rng, fixed=True)
                except Limit:
                    # Reject on the remaining observations using the conditional
                    # sample already drawn, retaining its importance weights.
                    return type(bank)(ids, room=bank.room), "rejection"
                method = "sampled-membership"
            if slots.stochastic:
                method = "importance"
            if scope.axis == 3:
                slots.excluded.add(CATS[scope.number - 1])
                slots.pools.clear()
            ids = result
            # The packed bridge already included this marginal price mass.
            # Still sample catalogue IDs conditional on it before intersecting
            # other scopes. Never pay the likelihood twice.
            weights *= (ratio > 0) if scope == prepaid else ratio
            if not weights.any():
                break
            assigned |= slots.in_scope(scope)[ids]
        return type(bank)(ids, room=bank.room), method


def _batch_rank(ids, tied, at, slots, weights, seed, amount, rep):
    # Each layout uses one random offset across its replicas. Preserve the
    # scalar walk's column order, pool normalisation and zero-mass skips.
    if type(slots) is not Slots or len(ids) % rep or not ids.size or ids.dtype.kind not in 'ui':
        return None
    layout = slots.layout
    group, col = np.nonzero(tied[::rep])
    top = ids[::rep]
    loc = at[::rep][group, col].astype(np.int64)
    # Unlabelled, unpinned positions have identical catalogue restrictions.
    loc[~np.isin(loc, list(slots.labels.keys() | slots.pins.keys()))] = -1
    base = len(layout.items) + 1
    codes = (loc + 1) * base + top[group, col].astype(np.int64)
    unique, inverse = np.unique(codes, return_inverse=True)
    prob = np.zeros(len(unique))
    pick = np.zeros(len(unique), ids.dtype)
    memo = {}
    for i, code in enumerate(unique.tolist()):
        pos, j = divmod(code, base)
        pool = slots.pool(pos - 1, j, False)
        if pool not in memo:
            norm = sum(float(layout.freq[x]) for x in pool)
            rows = [(x, float(layout.freq[x]) / norm)
                    for x in pool if layout.items[x][-1] == amount]
            if len(rows) > 1:
                return None
            memo[pool] = rows[0] if rows else (0, 0.)
        pick[i], prob[i] = memo[pool]

    cum = np.zeros(top.shape)
    choices = np.zeros_like(top)
    cum[group, col] = prob[inverse.ravel()]
    choices[group, col] = pick[inverse.ravel()]
    np.cumsum(cum, axis=1, out=cum)
    z = cum[:, -1]
    active = np.flatnonzero(z > 0)
    offset = np.arange(rep)
    rng = np.random.default_rng(seed + 50384)
    u = (rng.random((len(active), 1)) + offset) * z[active, None] / rep
    if (u[:, -1] >= z[active]).any():
        return None
    chosen = (u[:, :, None] < cum[active, None, :]).argmax(2)
    rows = active[:, None] * rep + offset
    picked = np.zeros_like(tied)
    picked[rows, chosen] = True
    ids[rows, chosen] = choices[active[:, None], chosen]
    weights *= np.repeat(z, rep)
    return picked


def rank_draw(bank, layout, at, tiles, weights, seed, key, amount, rep=12, *, slots=None):
    """Draw one uniformly selected tied item conditional on a displayed value.

    For possible index j let p_j be its catalogue mass at that price.
    Choose the witness in proportion to p_j, then draw one of its matching
    IDs. Other ties remain random. A later subtotal must keep that same ID.
    """
    if slots is None:
        slots = Slots(layout, tiles)
    rank = bank.a if key==8402 else bank.q
    tied = (rank==rank.max(axis=1,keepdims=True)) & (at>=0)
    picked = np.zeros_like(tied)
    ids = bank.ids.copy()
    if key == 8401 and len(ids) >= 192 and rep == 12:
        picked_batch = _batch_rank(ids, tied, at, slots, weights, seed, amount, rep)
        if picked_batch is not None:
            return type(bank)(ids, room=bank.room), picked_batch, tied
    rng = np.random.default_rng(seed+50384)
    memo = {}
    for start in range(0,len(ids),rep):
        end=start+rep
        choices=[]
        z=0.
        for col in np.flatnonzero(tied[start]).tolist():
            pool=slots.pool(int(at[start,col]),int(ids[start,col]),False)
            if pool not in memo:
                norm=sum(float(layout.freq[j]) for j in pool)
                memo[pool]=tuple((j,float(layout.freq[j])/norm)for j in pool if layout.items[j][-1]==amount)
            for j,p in memo[pool]:
                z+=p
                choices.append((z,col,j))
        # Pay the unnormalised sum now. Cancel the number of realized
        # matching ties when the regular end-of-plan likelihood is applied.
        weights[start:end]*=z
        if not z:
            continue
        for row,u in enumerate((rng.random()+np.arange(rep))*z/rep,start):
            for threshold,col,j in choices:
                if u<threshold:
                    break
            ids[row,col]=j
            picked[row,col]=True
    return type(bank)(ids,room=bank.room),picked,tied


class Limit(Exception):
    """Search budget exhausted, distinct from a completed zero-mass search."""


def conditioned_memberships(scope, slots, ids, at, assigned, weights, rng, seed):
    """Integrate hidden category membership after the grade subtotal.

    Choose whole layouts by their *post-grade* mass. The twelve replicas
    retain their conditional weights. Split the exact signed lattice across
    independent sets of rows, never split a constraint within one box.
    """
    from .mean_lattice import line
    from .neutral import constrain
    if not line(scope, ids.shape[1]):
        return None
    mass = weights.reshape(-1, 12).sum(1)
    eligible = np.flatnonzero(mass > 0)
    if not len(eligible):
        return None
    budget = min(144, max(48, len(mass)//12))
    keep, total = constrain(eligible, mass[eligible], budget, seed+82823)
    keep = np.asarray(keep)
    scaled = weights.reshape(-1, 12)[keep] * (total / mass[keep])[:,None]
    out = ids.copy()
    ratio = np.zeros(len(ids))

    def visit(blocks):
        checkpoint()
        rows = (blocks[:,None]*12 + np.arange(12)).ravel()
        answer = draw(scope, slots, ids[rows], at[rows], assigned[rows], weights[rows],
                      rng, centered=True, sparse=True, probe=True)
        if answer is None:
            if len(blocks) <= 2:
                return False
            mid = len(blocks)//2
            return visit(blocks[:mid]) and visit(blocks[mid:])
        out[rows], ratio[rows] = answer
        return True

    for i in range(0,len(keep),16):
        if not visit(keep[i:i+16]):
            # No partially solved subset may escape on a workspace miss.
            return None
    weights.fill(0)
    weights.reshape(-1,12)[keep] = scaled
    return out, ratio


def reduce_memberships(groups, weights, rep, seed):
    """Bound a large category solve after the first exact size price.

    The positive rows in a block share a physical layout. Resample blocks
    once before searching the second equality. Correct by the inclusion
    probability, even when different price draws have different weights.
    No clipping, replacement or duplication of a surviving layout.
    """
    width = sum(len(pools) * len(goals) for pools, goals in groups)
    n = len(weights) // rep
    if width < 30000 or n < 128:
        return groups, False
    from .neutral import constrain

    max_paths = max(48, (n+7)//8)
    # Rows whose possible additional count/price set is empty have no
    # probability of satisfying the observation.
    eligible = np.zeros_like(weights)
    for rows in groups.values():
        for i,_ in rows:
            eligible[i] = weights[i]
    mass = eligible.reshape(-1,rep).sum(1)
    valid = np.flatnonzero(mass>0)
    if len(valid) <= max_paths:
        return groups, False
    keep, total = constrain(valid,mass[valid],max_paths,seed+82823)
    ratio = np.zeros_like(mass)
    ratio[keep] = total/mass[keep]
    weights[:] = eligible * np.repeat(ratio,rep)
    subset = {}
    for key,group in groups.items():
        active = [(i,cols)for i,cols in group if weights[i]>0]
        if active:
            subset[key] = active
    return subset, True


class Slots:
    def __init__(self, layout, tiles):
        self.layout = layout
        self.labels = {t["y"] * 12 + t["x"]: t["c"] for t in tiles if t.get("c")}
        self.pins = {t["y"] * 12 + t["x"]: t["itemId"] for t in tiles if "itemId" in t}
        self.pools = {}
        self.stochastic = False
        self.bridge_seed = None
        self.open_quality = False
        self.excluded = set()

    def in_scope(self, scope):
        return np.array([scope.includes(x) for x in self.layout.items] + [False])

    def pool(self, loc, j, freeze):
        if loc in self.pins:
            return (self.pins[loc],)
        g, c, w, h, _ = self.layout.items[j]
        key = (loc if self.labels else None, g, c if freeze else None, w, h)
        if key not in self.pools:
            cat = self.labels.get(loc, c if freeze else None)
            rows = self.layout.pool(g, cat, (w, h))
            if not rows:
                raise ValueError("轮廓与图鉴冲突")
            self.pools[key] = tuple(
                i for i in rows[0][4] if self.layout.items[i][1] not in self.excluded
            )
            if not self.pools[key]:
                raise ValueError("品类与已知小计冲突")
        return self.pools[key]


def draw(scope, slots, ids, at, assigned, weights, rng, rep=12, fixed=False, *, centered=False, probe=False, sparse=False):
    """Weighted sum-product on catalogue buckets, then backward sample IDs.

    Each branch contributes a sum and, for an unknown denominator, a count.
    The same suffix can serve many layouts. A zero-price branch denotes
    non-membership. The original ID is preserved if the contribution is zero
    for every item in its pool.
    """
    items = slots.layout.items
    active = slots.in_scope(scope)
    prices = np.asarray([p // 50 for *_, p in items] + [0])
    relevant = active[ids]
    seen = assigned & relevant
    n_known = seen.sum(1)
    paid = (prices[ids] * seen).sum(1)
    counts = relevant.sum(1)
    if scope.axis == 1:
        counts = np.asarray([w * h for _, _, w, h, _ in items] + [0])[ids].sum(1)
    # Membership of every slot decided by an earlier category constraint
    # must be preserved, even when it missed the earlier target.
    latent = scope.axis == 2 and slots.open_quality
    optional = scope.axis == 3 or latent
    unknown = optional and scope.mean is not None and not fixed
    buckets = {}
    groups = defaultdict(list)
    possible = weights > 0
    out = ids.copy()
    ratio = np.zeros(len(ids))
    if unknown:
        feasible = [(n, s) for n in range(ids.shape[1] + 1) if (s := scope.goal(n)) is not None]
        # All sibling draws with the same remaining capacity and paid
        # subtotal share exactly the same count/sum targets in this scope.
        @lru_cache(4096)
        def targets(known, spent, slots_left, upper):
            return tuple((n-known, s-spent) for n,s in feasible
                         if known <= n <= known+slots_left and spent <= s <= spent+upper)

    def bucket(pool):
        if pool not in buckets:
            by_cost = defaultdict(list)
            for j in pool:
                by_cost[int(prices[j]) if active[j] else 0].append(j)
            norm = float(slots.layout.freq[list(pool)].sum())
            options = []
            for d, codes in by_cost.items():
                cdf = tuple(accumulate(float(slots.layout.freq[i]) for i in codes))
                options.append((d, cdf[-1] / norm, tuple(codes), cdf))
            buckets[pool] = (max(by_cost), tuple(options))
        return buckets[pool][0]

    from . import kernels
    # Build one lookup per (location, item), not one Python call per slot.
    # Only visit rows used by the original proposal, in the same RNG order.
    native = kernels.enabled() and len(ids) >= 192 and at.shape == ids.shape
    records = []
    for start in range(0, len(ids), rep):
        checkpoint()
        if not possible[start : start + rep].any():
            continue
        if (
            not unknown
            and scope.mean is not None
            and scope.goal(int(counts[start])) is None
            and not optional
        ):
            continue
        # A prior scope may leave different memberships for different draws.
        share = not fixed and not assigned[start : start + rep].any()
        if (
            not share
            and not fixed
            # Frozen positions can share their pool list even for a category.
            # The members, paid subtotal and count goal are still per draw.
            and np.all(assigned[start : start + rep] == assigned[start])
        ):
            share = True
        for row in range(start, start + rep, rep if share else 1):
            group = range(start, start + rep) if share else (row,)
            records.append((row, group))
    if native and records:
        ix = np.fromiter((r for r, _ in records), dtype=np.intp)
        choose = (at[ix] >= 0) & ~assigned[ix]
        if not optional or fixed:
            choose &= relevant[ix]
        size = len(items)+1
        code = at[ix].astype(np.int64)*size + ids[ix]
        used = np.flatnonzero(np.bincount(code[choose]))
        table = np.zeros(int(used[-1])+1 if len(used) else 1, np.int32)
        pools = [slots.pool(*divmod(int(j), size), fixed) for j in used]
        ranked = sorted({(bucket(pool),pool) for pool in pools if bucket(pool)})
        ranks = {p:j for j,(_,p) in enumerate(ranked,1)}
        table[used] = [ranks.get(p,0) for p in pools]
        keys = np.zeros(code.shape,np.int32)
        keys[choose] = table[code[choose]]
        order, columns = kernels.ranked(keys)
        lengths = np.count_nonzero(order,axis=1).tolist()
        specs = {}
    for idx,(row,group) in enumerate(records):
        if not idx % 128:
            checkpoint()
        if native:
            k = lengths[idx]
            token = order[idx,:k].tobytes()
            if token not in specs:
                selected = [ranked[j-1] for j in order[idx,:k].tolist()]
                specs[token] = tuple(p for _,p in selected), sum(v for v,_ in selected)
            spec, upper = specs[token]
            cols = tuple(columns[idx,:k].tolist())
        else:
            parts = []
            choose = (at[row]>=0) & ~assigned[row]
            if not optional or fixed:
                choose &= relevant[row]
            for col in np.flatnonzero(choose).tolist():
                pool = slots.pool(int(at[row,col]),int(ids[row,col]),fixed)
                cost = bucket(pool)
                if cost:
                    parts.append((cost,pool,col))
            parts.sort(reverse=True)
            spec = tuple(pool for _,pool,_ in parts)
            cols = tuple(col for _,_,col in parts)
            upper = sum(cost for cost,_,_ in parts)
        for i in group:
            if not possible[i]:
                continue
            if unknown:
                goals = targets(int(n_known[i]), int(paid[i]), len(spec), upper)
            else:
                amount = scope.goal(
                    int(counts[i])
                    if scope.mean is not None or not optional
                    else int(bool(scope.total))
                )
                if amount is None or amount < paid[i]:
                    continue
                goals = ((-1, int(amount - paid[i])),)
            if goals:
                groups[spec, goals].append((i, cols))
    if not groups:
        return out, ratio
    if unknown and latent:
        from .quality import batches
        return batches(scope,groups,buckets,out,ratio,rng)
    if unknown and centered:
        from .mean_lattice import draw_mean
        result = draw_mean(scope, groups, buckets, out, ratio, rng, sparse=sparse)
        if result is not None or probe:
            return result
    compressed = False
    if unknown and slots.bridge_seed is not None:
        groups,compressed=reduce_memberships(groups,weights,rep,slots.bridge_seed)
    max_goal = max(s for spec, goals in groups for n, s in goals)
    if max_goal > MAX_SUM_UNITS:
        # One high four-cell mean can exceed the dense limit for a whole
        # batch. Only use the compressed solver with its own allocation caps.
        if (scope.axis == 5 and scope.number == 4 and scope.mean is not None
                and not fixed and not unknown and max_goal <= 1_000_000):
            from .sum_lattice import draw_sum

            return draw_sum(groups, buckets, out, ratio, rng, max_goal)
        raise Limit
    # A category subtotal has a single target too. Its non-members
    # contribute zero with their full probability, never a guessed count.
    subtotal = scope.axis == 3 and scope.mean is None
    if not unknown and not fixed and (scope.axis in (1, 2, 5) or subtotal) and max_goal > 20000:
        from .sum_lattice import draw_sum

        return draw_sum(groups, buckets, out, ratio, rng, max_goal)
    cap = (1 << (max_goal + 1)) - 1
    budget = 1500000
    # Share convolution tables across permutations of the same suffix.
    # A dense vector is faster for common price sums. Sparse feasibility
    # bitsets bound the count/mean search and large price domains.
    single = not unknown and max_goal <= 20000 and not fixed
    allocated = 0

    if single:
        from .sampling import exact_sum
        meta = {p: (0, 1, high) for p, (high, _) in buckets.items()}
        native_sum = exact_sum(groups, buckets, out, ratio, rng, max_goal, meta, 1, dense=True)
        if native_sum is not None:
            return native_sum

    # Intern suffixes once per request. The inner probability recursion
    # otherwise allocates and hashes long nested tuples for every branch.
    nodes = {}
    options = [None]
    rest = [0]
    length = [0]

    def intern(pools):
        suffix = 0
        for pool in reversed(pools):
            key = pool, suffix
            if key not in nodes:
                nodes[key] = len(rest)
                options.append(buckets[pool])
                rest.append(suffix)
                length.append(1 + length[suffix])
            suffix = nodes[key]
        return suffix

    @lru_cache(None)
    def table(spec):
        nonlocal allocated
        if not spec:
            return np.ones(1)
        prev = table(rest[spec])
        size = min(max_goal + 1, len(prev) + options[spec][0])
        allocated += size
        if allocated > 12500000:
            raise Limit
        a = np.zeros(size)
        if kernels.polynomial(a,prev,1,options[spec][1],0,1):
            return a
        for d, pr, *_ in options[spec][1]:
            if d < size:
                a[d : d + len(prev)] += pr * prev[: size - d]
        return a

    @lru_cache(None)
    def reachable(spec, n):
        nonlocal budget
        if n > length[spec] or n < -1:
            return 0
        if not spec:
            return 1
        budget -= 1 + max_goal // 2000
        if budget < 0:
            raise Limit
        bits = 0
        positive = None
        tail = rest[spec]
        for d,pr,codes,dist in options[spec][1]:
            if d==0:
                bits |= reachable(tail,n)
            elif n and d<=max_goal:
                if positive is None:
                    positive=reachable(tail,n-1 if n>0 else n)
                bits |= positive << d
        return bits & cap

    # Keep the same exact recurrence, shared by every layout with this
    # suffix. Index by the residual sum within each child instead of an
    # independent three-object cache lookup on each transition.
    @lru_cache(None)
    def state(spec, n):
        bits = reachable(spec, n)
        by_sum = {0: 1.0} if not spec else {}
        bitmap = bits.to_bytes((bits.bit_length() + 7) // 8, "little")
        branches = []
        if bits and spec:
            for d, pr, _, _ in options[spec][1]:
                if d > max_goal or n == 0 and d:
                    continue
                k = n - 1 if d and n > 0 else n
                child = rest[spec]
                sub, mask, edges = state(child, k)
                if mask:
                    branches.append((d, pr, sub, mask, edges))
        return by_sum, bitmap, tuple(branches)

    def ways(spec, n, s):
        if s < 0:
            return 0.0
        if single:
            v = table(spec)
            return float(v[s]) if s < len(v) else 0.0
        if not (reachable(spec, n) >> s) & 1:
            return 0.0
        return weight(spec, n, s)

    def weight(spec, n, s):
        memo, _, edges = state(spec, n)
        v = memo.get(s)
        return v if v is not None else walk(memo, edges, s)

    def walk(memo, edges, s):
        nonlocal budget
        budget -= 1
        if not budget % 1024: checkpoint()
        if budget < 0:
            raise Limit
        value = 0.0
        for d, pr, child, mask, following in edges:
            j = s - d
            index = j >> 3
            if 0 <= index < len(mask) and mask[index] & (1 << (j & 7)):
                v = child.get(j)
                if v is None:
                    v = walk(child, following, j)
                value += pr * v
        memo[s] = value
        return value

    # Broad, unknown category counts can make exact mass enumeration
    # prohibitive. Propose only reachable branches, correcting every
    # proposal probability in the particle weight. No synthetic totals.
    guide = unknown and sum(len(key) * len(goals) for key, goals in groups) > 3500
    if guide:
        slots.stochastic = True

    def solve(engine=None):
        nonlocal budget, allocated
        for (pools, goals), rows in groups.items():
            checkpoint()
            if engine:
                values = engine.evaluate(pools, goals, fixed or guide)
                if guide:
                    goals = tuple(g for g,hit in zip(goals,values) if hit)
                    if not goals:
                        continue
                else:
                    cdf = tuple(accumulate(values))
                    if not cdf[-1]:
                        continue
            spec = None if engine else intern(pools)
            if (fixed or guide) and budget < 500000:
                reachable.cache_clear()
                state.cache_clear()
                budget = 1500000
            # Memory budget applies to cached suffixes, not the number of
            # candidate worlds. Eviction changes runtime only. Never switch
            # to flat rejection because a larger request filled this cache.
            if single and allocated+(1+max_goal)*len(pools)>12500000:
                table.cache_clear()
                allocated=0
            if guide and not engine:
                goals = tuple((n, s) for n, s in goals if reachable(spec, n) >> s & 1)
                if not goals:
                    continue
            if guide:
                probs = [sum(pr for d, pr, *_ in buckets[k][1] if d) for k in pools]
                mu = sum(probs)
                var = max(1.0, sum(p * (1 - p) for p in probs))
                mix = np.array([np.exp(-0.5 * (n - mu) ** 2 / var) + 0.001 for n, s in goals])
                mix /= mix.sum()
                cdf = mix.cumsum()
            if engine:
                draws = rng.random((len(rows), 1 + len(pools) * 2))
                engine.sample(pools,goals,rows,draws,cdf,mix if guide else None,out,ratio)
                continue
            if guide:
                draws = rng.random((len(rows), 1 + length[spec] * 2))
                for (i, positions), u in zip(rows, draws):
                    choice = bisect_right(cdf, u[0])
                    n, s = goals[choice]
                    mass = 1.0 / mix[choice]
                    tail = spec
                    for j, col in enumerate(positions):
                        bucket = options[tail][1]
                        tail = rest[tail]
                        opts = []
                        norm = 0.0
                        # Integrate the small residuals exactly. A change in
                        # proposal is corrected by norm/suffix below.
                        exact = n <= (4 if compressed else 7)
                        positive = None
                        for d,prior,codes,dist in bucket:
                            if d>s or (not n and d):
                                continue
                            if d:
                                count=n-1
                                if positive is None:
                                    positive=reachable(tail,count)
                                bits=positive
                            else:
                                count=n
                                bits=reachable(tail,count)
                            residual=s-d
                            if (bits >> residual) & 1:
                                suffix=weight(tail,count,residual) if exact else 1.0
                                norm+=prior*suffix
                                opts.append((norm,count,residual,codes,dist,suffix))
                        t = u[1 + 2 * j] * norm
                        for end, n, s, codes, dist, suffix in opts:
                            if t < end:
                                break
                        mass *= norm / suffix
                        out[i, col] = codes[bisect_right(dist, u[2 + 2 * j] * dist[-1])]
                    if s or n:
                        raise AssertionError("unmatched residual")
                    ratio[i] = mass
                continue
            cdf = tuple(accumulate(ways(spec, n, s) for n, s in goals))
            if not cdf[-1]:
                continue
            draws = rng.random((len(rows), 1 + length[spec] * 2))
            for (i, positions), u in zip(rows, draws):
                n, s = goals[bisect_right(cdf, u[0] * cdf[-1])]
                tail = spec
                for p, col in enumerate(positions):
                    choice = u[1 + 2 * p] * ways(tail, n, s)
                    for d, prior, codes, dist in options[tail][1]:
                        if d > s or not n and d:
                            continue
                        count = n - int(n > 0 and d > 0)
                        choice -= prior * ways(rest[tail], count, s - d)
                        if choice < 0:
                            break
                    else:
                        raise Limit
                    out[i, col] = codes[bisect_right(dist, u[2 + 2 * p] * dist[-1])]
                    n, s, tail = count, s - d, rest[tail]
                if s or n > 0:
                    raise AssertionError("unmatched residual")
                ratio[i] = cdf[-1]
        return out, ratio

    try:
        # Leave the signed lattice, dense sums and the support gates intact.
        # Only replace the count/sum fallback, including fixed memberships.
        if (native and not single and (unknown or fixed)
                and hasattr(kernels.lib, "residual_prices") and isinstance(rng,np.random.Generator)):
            saved = rng.bit_generator.state
            try:
                depth = (4 if compressed else 7) if guide else 0
                return solve(kernels.Residual(groups, buckets, max_goal, depth, budget))
            except (kernels.ResidualFallback, MemoryError):
                # Workspace errors may follow completed draws. Limit and
                # cancellation must instead propagate at their original point.
                rng.bit_generator.state=saved
                out[:]=ids
                ratio.fill(0)
        return solve()
    finally:
        table.cache_clear()
        state.cache_clear()
        reachable.cache_clear()
