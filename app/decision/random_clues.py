"""Price random reveals by integrating over the objects the player might see."""

from valuation.work import checkpoint
import numpy as np
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb
from game_rules import REVEAL_FIELDS as FIELDS


@lru_cache(maxsize=8)
def combination_table(draw):
    return np.array([[comb(n, k) for k in range(draw+1)] for n in range(121)], dtype=float)


def grade_outcomes(counts, draw):
    """P(unordered hand | eligible counts), including short and empty hands."""
    n = counts.sum(1)
    take = np.minimum(n, draw)
    table = combination_table(draw)
    den = table[n, take]
    columns = []
    hands = []
    for size in np.unique(take):
        for codes in combinations_with_replacement(range(counts.shape[1]), int(size)):
            multiplicity = np.bincount(codes, minlength=counts.shape[1])
            col = (take == size) / den
            for g in np.flatnonzero(multiplicity):
                col *= table[counts[:, g], multiplicity[g]]
            if col.any():
                columns.append(col)
                hands.append(tuple(codes))
    return hands, np.column_stack(columns)


def joint_grades(post, live, draw, future, utility, folds, free):
    """Integrate all visible grades, scoring one action for the whole hand.

    Group by count vector first. Each layout's price variants share the
    same fold. No independent draws for the two sides of a comparison.
    """
    w, v = post["w"], post["v"]
    q = post["source"].q
    codes = np.where(q<=free, 0, q)
    counts = np.stack([(live & (codes == g)).sum(1) for g in range(6)],axis=1)
    active = np.flatnonzero(w > 0)
    kinds,inv = np.unique(counts[active],axis=0,return_inverse=True)
    hands, probabilities = grade_outcomes(kinds,draw)
    groups = int(future.max()) + 1
    indices = ((folds[active]*groups + future[active])*len(kinds)+inv.ravel())
    size = 4*groups*len(kinds)

    def cross(x):
        obs = np.bincount(indices,weights=x[active],minlength=size).reshape(4,groups,-1)
        by_hand = obs @ probabilities
        return by_hand, by_hand.sum(0,keepdims=True)-by_hand

    def total(z):
        return z.sum(-1,keepdims=True)

    mass, training = cross(w)
    sums, values = cross(w*v)
    squares = cross(w*v*v)[0]
    norm = np.maximum(1e-14,total(training))
    mean = total(values)/norm
    # Preserve the parent policy for rare or unseen signals.
    smoothing = 2/max(1,post.get("layouts",post["ess"]))
    after = (values+smoothing*mean)/(training+smoothing)
    def error(pred):
        return round(np.sqrt(max(0.,float((squares-2*sums*pred+mass*pred**2).sum()))))

    if post.get("_ceiling_payoffs"):
        from .clue_value import cap_row
        test = np.stack([cross(u)[0] for u in utility])
        def score(pred):
            return np.take_along_axis(test,cap_row(pred,len(test))[None],axis=0)[0]
        gain = float((score(after)-score(mean)).sum()) if len(hands)>1 else 0.
        return gain,error(mean),error(after),len(hands)
    test, train = map(np.stack,zip(*(cross(u) for u in utility)))
    parent = total(train)
    refined = train+smoothing*parent/norm
    if post.get("opponents") is not None:
        def evaluate(quality):
            return np.take_along_axis(test,quality.argmax(0)[None],axis=0)[0]
    else:
        def evaluate(quality):
            return (test*(quality>0)).mean(0)
    differences = evaluate(refined)-evaluate(parent)
    # The old maximum over separate draw sizes could select a lucky
    # single-card experiment. Use just this hand and its common baseline.
    gain = float(differences.sum()) if len(hands)>1 else 0.
    return (gain if post.get("_paired") else max(0.,gain)),error(mean),error(after),len(hands)


def probabilities(n, draw, cols):
    # Rank objects by the usefulness of their *visible* signal on training
    # folds. Chance that a rank is the first available in a uniform subset.
    rank = np.arange(cols)
    take = np.minimum(n, draw)
    product = take / np.maximum(n, 1)
    p = np.broadcast_to(product[:, None], (len(n), cols)).copy()
    for j in range(1, draw):
        p *= np.where(
            (take > j)[:, None],
            np.maximum(0, n[:, None] - rank - j) / np.maximum(1, n[:, None] - j),
            1.0,
        )
    return np.where(rank < n[:, None], p, 0.0)


@lru_cache(maxsize=48)
def rank_probabilities(cols):
    # A rank's probability depends only on the number of eligible items.
    n = np.arange(cols + 1)
    return tuple(probabilities(n, k, cols) for k in range(1, 7))


def score(post, signal, future, utility, folds, live=None, single=False):
    """An implementable policy: act on the strongest visible object, or
    ignore it. Integrate the rank of that object without drawing a random
    subset. This does not claim exact optimal play for joint multi-reveals.
    """
    v, w = post["v"], post["w"]
    if live is None:
        live = post["source"].v > 0
    # If the requested pool is empty, a verified 'nothing new' is
    # itself an outcome. Never silently drop that box or divide by zero.
    empty = ~live.any(1)
    if empty.any():
        live = np.column_stack((live, empty))
        signal = np.column_stack((signal, np.full(len(empty), -1)))
    n = live.sum(1)
    row, col = np.where(live & (w > 0)[:, None])
    if not len(row):
        return np.zeros(6), 0, 0
    # Encode bounded integer signals in sorted order without sorting all
    # price siblings. Sparse or external codes still use the general path.
    values = signal[row, col]
    low, high = int(values.min()), int(values.max())
    if values.dtype.kind in "iu" and high - low < min(262144, 4 * len(values)):
        offset = values.astype(np.intp, copy=False) - low
        sig = (np.bincount(offset) > 0).cumsum()[offset] - 1
    else:
        sig = np.unique(values, return_inverse=True)[1].ravel()
    width = sig.max() + 1
    inv = sig + width * future[row]
    ng = width * int(future.max() + 1)
    index = folds[row] * ng + inv
    bins = 4 * ng

    def aggregate(x):
        h = np.bincount(index, weights=(x / n)[row], minlength=bins).reshape(4, ng)
        return h.sum(0) - h

    mass = aggregate(w)
    sums = aggregate(w * v)
    # Parent = what this player could already infer on the same fold,
    # including the future free skill, without paying for the reveal.
    parent = folds * int(future.max() + 1) + future

    def baseline(x):
        h = np.bincount(parent, weights=x, minlength=4 * (int(future.max() + 1))).reshape(4, -1)
        return (h.sum(0) - h).reshape(-1)

    norm = baseline(w)
    safe = np.maximum(1.0e-12, norm)
    prior = baseline(w * v) / safe
    smooth = 2.0 / max(1, post.get("layouts", post["ess"])) / max(1.0, float(w @ n))
    estimate = (sums.ravel() + smooth * np.repeat(prior, width)) / (mass.ravel() + smooth)
    before = np.sqrt(w @ ((v - prior[parent]) ** 2))
    after = np.sqrt(np.sum(w[row] / n[row] * (v[row] - estimate[index]) ** 2))
    # Summed across ticks, evaluating a threshold via prefix sums avoids
    # materialising a prices x boxes x objects array.
    if post.get("_ceiling_payoffs"):
        from .clue_value import cap_row
        size = 1
        base = np.repeat(cap_row(prior, len(utility)), width)
        chosen = cap_row(estimate, len(utility))
        diff = utility[chosen[index], row] - utility[base[index], row]
        priority = np.abs(estimate - np.repeat(prior, width))
    elif post.get("opponents") is not None:
        # Choose an entire bidding policy on the other folds. Score its
        # incremental net against the uninformed policy on held-out rows.
        size = 1
        parent_value = np.array([baseline(u) for u in utility])
        parent_choice = parent_value.argmax(0)
        base = np.repeat(parent_choice, width)
        best = np.full(bins, -np.inf)
        previous = np.zeros(bins)
        chosen = np.zeros(bins, int)
        for i, u in enumerate(utility):
            checkpoint()
            up = aggregate(u).ravel() + smooth * np.repeat(parent_value[i] / safe, width)
            old = base == i
            previous[old] = up[old]
            better = up > best
            chosen[better] = i
            best[better] = up[better]
        priority = (best - previous) / (mass.ravel() + smooth)
        diff = utility[chosen[index], row] - utility[base[index], row]
    else:
        size = len(utility)
        cutoff = np.zeros(bins, int)
        base = np.zeros(len(norm), int)
        priority = np.zeros(bins)
        for u in utility:
            checkpoint()
            a = baseline(u)
            up = aggregate(u).ravel() + smooth * np.repeat(a / safe, width)
            cutoff += up > 0
            base += a > 0
            priority += np.where(np.repeat(a > 0, width), np.maximum(-up, 0), np.maximum(up, 0))
        priority /= mass.ravel() + smooth
        prefix = np.vstack((np.zeros(len(w)), utility.cumsum(0)))
        diff = prefix[cutoff[index], row] - prefix[base[parent[row]], row]
    if single:
        gain = float(np.sum(diff / n[row])) / size
        if not post.get("_paired"):gain=max(0.,gain)
        return np.array([gain]), round(before), round(after)
    # If every visible outcome leaves the held-out payoff unchanged,
    # all subset sizes have zero gain, regardless of their ranking.
    if not np.any(diff):
        return np.zeros(6), round(before), round(after)
    # Break ties on visible fields only. Dummy cells sort after every item.
    # Within one box all signals have the same fold and future. Rank
    # each distinct signal once, keeping the same visible tie-break.
    order_key = np.lexsort((np.arange(bins), -priority))
    ranks = np.empty(bins, dtype=np.int32)
    ranks[order_key] = np.arange(bins)
    rank = np.full(live.shape, bins, dtype=np.int32)
    rank[row, col] = ranks[index]
    order = np.argsort(rank, axis=1, kind="stable")
    score = np.zeros(live.shape)
    score[row, col] = diff
    ranked = np.take_along_axis(score, order, axis=1)
    # Only pool size and rank affect the chance of selecting this entry.
    cols = live.shape[1]
    grouped = np.bincount((n[:, None] * cols + np.arange(cols)).ravel(),
                          weights=ranked.ravel(), minlength=(cols + 1) * cols)
    result = [(grouped * table.ravel()).sum() / size for table in rank_probabilities(cols)]
    return (np.array(result) if post.get("_paired") else np.maximum.accumulate(np.maximum(0, result))), round(before), round(after)




def candidates(post, family, op):
    """Choose the population before projecting onto individual clue fields."""
    bank = post["source"]
    live = bank.v > 0
    if family != 2:
        by = {14: bank.q, 15: bank.a, 16: bank.v}[family]
        return live & (by == by.max(1)[:, None])
    if "at" not in post:
        return live
    at = post["at"]
    known = {
        "s": post.get("visible_positions", ()),
        "q": list(post.get("known_grades", {})),
        "c": post.get("known_categories", ()),
        "p": post.get("known_items", ()),
    }
    seen = live.copy()
    for field in FIELDS[op]:
        seen &= np.isin(at, known[field])
    return live & ~seen


def dense_codes(signal):
    """Equivalent to sorted unique inverse for compact integer signals."""
    if signal.size and signal.dtype.kind == "i":
        lo = int(signal.min())
        span = int(signal.max()) - lo + 1
        if span <= min(262144, signal.size * 2):
            keys = signal.astype(np.intp, copy=False) - lo
            ranks = (np.bincount(keys.ravel()) > 0).cumsum() - 1
            return ranks[keys]
    return np.unique(signal, return_inverse=True)[1].reshape(signal.shape)


def duplicate_risk(post, live, op):
    # Rank draws still include known ties. Average within each box first.
    at=post.get('at')
    if at is None:return None
    known={'s':post.get('visible_positions',()),'q':post.get('known_grades',{}),
           'c':post.get('known_categories',()),'p':post.get('known_items',())}
    visible=set.intersection(*(set(known[f]) for f in FIELDS[op]))
    if not visible:return 0.
    rows,cols=np.nonzero(live)
    hit=np.isin(at[rows,cols],list(visible))
    n=len(live)
    rate=np.bincount(rows[hit],minlength=n)/np.maximum(1,np.bincount(rows,minlength=n))
    return float(np.clip(post['w']@rate,0,1))


def evaluate(post, op, draw, future, utility, folds, items, stage=4, *, family=2, free=0, prepared=None):
    # Uniform among all ties, not a single simulated draw per box.
    # Random cards are modelled as sampling only targets missing a field. A reveal
    # that does not actually appear on screen is never recorded as absence.
    cache = post.setdefault("_reveal", {})
    bank = post["source"]
    w = post["w"]
    # One single_path call owns this scratch space. Only the continuation
    # label and payoff change between its possible auction endings.
    if prepared is None:
        prepared = {}
    if not prepared:
        live = candidates(post, family, op)
        at = post.get("at")
        pos = np.zeros_like(bank.q)
        if at is not None:
            pos = np.where(np.isin(at, post.get("visible_positions", [])), at.astype(int) + 1, 0)
        n = live.sum(1)
        population = (live.shape, np.packbits(live).tobytes())
        prepared["pool"] = live, pos, n, population
    live, pos, n, population = prepared["pool"]
    branches = future.tobytes()
    def field(code):
        key = (
            family,
            population,
            code,
            free,
            stage if post.get("opponents") is not None else 0,
            branches,
            draw if post.get("_ceiling_payoffs") else draw == 1,
        )
        if key not in cache:
            fields = FIELDS[code]
            # A card's encoded hand stays identical across auction endings
            # until a new free grade changes its observable fields. Cache only
            # the current encoding, never the future group, payoff or policy.
            joint = post.get("_ceiling_payoffs") and draw > 1
            encoding = (code, free if family == 2 and "p" not in fields else 0)
            if joint and prepared.get("encoding") == encoding:
                ids = prepared["codes"]
            else:
                if code == 4:
                    signal = pos * (len(items) + 1) + bank.ids
                else:
                    signal = pos
                    if "s" in fields:
                        if "shape" not in prepared:
                            prepared["shape"] = np.array([t[2]*16+t[3] for t in items]+[0])[bank.ids]
                        signal = signal * 256 + prepared["shape"]
                    if "q" in fields:
                        signal = signal * 8 + bank.q
                    if "c" in fields:
                        signal = signal * 8 + bank.c
                if encoding[1]:
                    residual = bank.c if "c" in fields else 0
                    signal = np.where(bank.q <= free, -2 - residual, signal)
                if joint:
                    ids = dense_codes(signal)
                    prepared["encoding"], prepared["codes"] = encoding, ids
            if joint:
                gain, before, after = joint_categories(post, live, pos, draw, future, utility, folds,
                                                       signal=ids, prepared=prepared)
                cache[key] = np.full(draw, gain), before, after
            else:
                cache[key] = score(post, signal, future, utility, folds, live, single=draw == 1)
        return cache[key]

    multi_category = family == 2 and op == 5 and draw > 1
    whole_grade = family == 2 and op == 2
    support = None
    if whole_grade and not pos[live & (w>0)[:,None]].any():
        gain,before,after,support=joint_grades(post,live,draw,future,utility,folds,free)
    elif whole_grade:
        # When a silhouette still lacks quality, the newly revealed position
        # links it to that exact item. Keep that extra observable signal.
        signal=pos*8+bank.q
        if free:signal=np.where(bank.q<=free,0,signal)
        gain,before,after=joint_categories(post,live,pos,draw,future,utility,folds,signal=signal)
    elif multi_category:
        gain, before, after = joint_categories(
            post, live, pos, draw, future, utility, folds, prepared=prepared
        )
    else:
        gains, before, after = field(op)
        gain = gains[draw - 1]
    if not post.get("_ceiling_payoffs") and (family != 2 or op in (3, 4, 6, 7, 8)):
        for code, fields in FIELDS.items():
            if code == op or not set(fields) < set(FIELDS[op]):
                continue
            if family == 2 and code not in (1, 2, 5):
                continue
            gain = max(gain, field(code)[0][draw - 1])
    joint_hand = draw > 1 and bool(multi_category or whole_grade or post.get("_ceiling_payoffs"))
    info = {
        "before": before,
        "after": after,
        "oneItem": not joint_hand,
        "jointDraw": draw if joint_hand else None,
        "outcomes": support,
        "available": float(w @ (n > 0)),
        "meanPool": float(w @ n),
        "hitA": float(w @ ((live & (bank.q == 3)).sum(1) / np.maximum(n, 1))),
    }
    if family in (14,15,16) and draw==1:
        key=('duplicate',family,op)
        if key not in prepared:prepared[key]=duplicate_risk(post,live,op)
        if prepared[key] is not None:info['duplicateRisk']=prepared[key]
    if whole_grade:
        # Chance of at least one S/Z, over the entire hand. A short or
        # empty pool contributes only the items that can actually appear.
        nonrare=(live & (bank.q<4)).sum(1)
        miss=np.ones(len(n))
        for j in range(draw):
            miss*=np.where(n>j,np.maximum(0,nonrare-j)/np.maximum(1,n-j),1.)
        info["hitRare"]=float(np.clip(w@(1.-miss),0.,1.))
    if whole_grade and np.all(n[w > 0] > 0) and np.unique(np.minimum(n[w>0],draw)).size==1:
        possible = np.unique(bank.q[live & (w > 0)[:, None]])
        if len(possible) == 1 and not pos[live & (w > 0)[:, None]].any():
            # A grade-only reveal with one common outcome cannot change
            # the action. A missing-target outcome was ruled out above.
            from game_rules import GRADES

            info["sameGrade"] = GRADES[int(possible[0]) - 1]
            gain = 0.0
    return float(gain), info


def joint_categories(post, live, pos, draw, future, utility, folds, *,signal=None, prepared=None):
    """Score a policy observing the entire random subset, without replacement.

    Fit the marginal effect of each visible (location, category) on the
    training layouts. Add the effects for the actual subset, then score the
    resulting *single* bidding action out of fold. This is an additive
    approximation, not perfect information about the identities.
    """
    w, v, bank = post["w"], post["v"], post["source"]
    if prepared is None:
        prepared = {}
    if "active" not in prepared:
        prepared["active"] = np.where(live & (w > 0)[:, None])
    rows, cols = prepared["active"]
    if not len(rows):
        return 0.0, 0, 0
    count = prepared["pool"][2] if "pool" in prepared else live.sum(1)
    col = np.arange(len(w))[:, None, None]
    # Future branches change the payoff but not the random hand. Limit
    # retention to one exact population per posterior, including draw seed.
    population = prepared["pool"][3] if "pool" in prepared else (live.shape, np.packbits(live).tobytes())
    permutation = post.get("_drawSeed", 13009), bool(post.get("_paired")), population
    token = permutation, draw
    saved = post.get("_hand_indices")
    if saved is not None and saved[0] == token:
        _, ix, repeats, k, _ = saved
    else:
        k = min(int(count.max()), draw)
        # Several uniformly distributed, negatively correlated subsets per box.
        # Spread their starts around a random permutation so rare items aren't
        # accidentally left out of every draw. Never repeat a piece in one hand.
        # Balanced starts across a uniform random permutation. Give every
        # object a chance in each box, including rare singletons. Each hand
        # retains identical mass and never repeats an item.
        # Two independent balanced covers avoid evaluating every hand
        # against the very same neighbours on a single random circle.
        repeats = 2*max(4,(int(count.max())+k-1)//k) if post.get("_paired") else 8
        # All boxes with the same population size use the same offsets.
        # Keep independent permutations and both covers for every box.
        sizes = np.arange(int(count.max()) + 1)[:, None, None]
        offsets = sizes * np.arange(repeats)[None, :, None] // repeats
        ranks = (offsets + np.arange(k)) % np.maximum(1, sizes)
        index_type = np.min_scalar_type(live.shape[1]-1)
        rank = ranks.astype(index_type)[count]
        # A different hand size changes only the ranks, not the random
        # permutations. Keep the combined per-posterior cache bounded.
        if saved is not None and saved[0][0] == permutation:
            orders = saved[4]
        else:
            rng = np.random.default_rng(permutation[0])
            orders = tuple(np.where(live, rng.random(live.shape), 2.).argsort(axis=1).astype(index_type)
                           for _ in range(2 if permutation[1] else 1))
        if permutation[1]:
            ix = np.concatenate((orders[0][col, rank[:,::2]], orders[1][col, rank[:,1::2]]), axis=1)
        else:
            ix = orders[0][col, rank]
        if ix.nbytes + sum(a.nbytes for a in orders) <= 8 * 1024 * 1024:
            post["_hand_indices"] = token, ix, repeats, k, orders
    if signal is None:
        if "category_signal" not in prepared:
            prepared["category_signal"] = pos * 8 + bank.c
        signal = prepared["category_signal"]
    width = int(signal.max()) + 1
    groups = int(future.max()) + 1
    # The scratch table belongs to a single card, draw and posterior. A
    # different free reveal or hand changes the signal or index identity.
    policy = prepared.get("hand_policy")
    if (policy is not None and post.get("_ceiling_payoffs") and
            policy[0] is ix and policy[1] is signal and policy[2] is folds and
            policy[3] == len(utility) and np.array_equal(policy[4], future)):
        _, _, _, _, _, pick, original, errors = policy
        col = np.arange(len(w))
        gain = (utility[pick,col[:,None]] - utility[original,col][:,None]).sum() / repeats
        return (float(gain) if post.get("_paired") else max(0., float(gain)), *errors)
    parent = folds * groups + future
    bucket = parent[rows] * width + signal[rows, cols]
    size = 4 * groups
    # Indexing all hands is costly. Reuse the exact integer labels when
    # both the hand and the signal are unchanged between branches.
    projection = prepared.get("projection")
    if projection is not None and projection[0] is ix and projection[1] is signal:
        labels = projection[2]
    else:
        labels = signal[col, ix]
        if labels.nbytes <= 12 * 1024 * 1024:
            prepared["projection"] = ix, signal, labels
    take = parent[:, None, None] * width + labels
    visible = np.arange(k) < count[:, None, None]

    def train(a, ids, bins):
        m = np.bincount(ids, weights=a, minlength=bins).reshape(4, -1)
        return (m.sum(0) - m).ravel()

    base_mass = train(w, parent, size)
    divisor = np.maximum(1, count[rows])
    mass = train(w[rows] / divisor, bucket, size * width)
    smooth = 2 / max(1, post.get("layouts", post["ess"])) / max(1.0, float(w @ count))

    def predict(weighted):
        mean = train(weighted, parent, size) / np.maximum(base_mass, 1e-12)
        prior = mean[parent]
        cell = train(weighted[rows] / divisor, bucket, size * width)
        delta = (cell - mass * np.repeat(mean, width)) / (mass + smooth)
        return prior, prior[:, None] + (delta[take] * visible).sum(2)

    before, after = predict(w * v)
    if post.get("_ceiling_payoffs"):
        from .clue_value import cap_row
        pick = cap_row(after, len(utility))
        original = cap_row(before, len(utility))
        col = np.arange(len(w))
        gain = (utility[pick,col[:,None]] - utility[original,col][:,None]).sum() / repeats
    elif post.get("opponents") is not None:
        # Streaming argmax keeps two score arrays, instead of materializing
        # every strategy x box x hand twice. Strict > preserves first ties.
        base, updated = predict(utility[0])
        pick = np.zeros_like(updated, dtype=np.intp)
        original = np.zeros_like(base, dtype=np.intp)
        for j,row in enumerate(utility[1:],1):
            if j%8==0:checkpoint()
            b,u = predict(row)
            np.copyto(original,j,where=b>base)
            np.copyto(pick,j,where=u>updated)
            np.maximum(base,b,out=base)
            np.maximum(updated,u,out=updated)
        col = np.arange(len(w))
        gain = (utility[pick,col[:,None]] - utility[original,col][:,None]).sum() / repeats
    else:
        pred = [predict(row) for row in utility]
        base, updated = map(np.stack, zip(*pred))
        gain = np.sum(utility * ((updated > 0).mean(2) - (base > 0))) / len(utility)
    error = (v[:, None] - after) ** 2
    errors = round(np.sqrt(w @ ((v - before) ** 2))), round(np.sqrt(w @ error.mean(1)))
    if post.get("_ceiling_payoffs") and pick.size <= 2_000_000:
        prepared["hand_policy"] = (ix, signal, folds, len(utility), future.copy(),
                                   pick.astype(np.min_scalar_type(len(utility))), original, errors)
    return (float(gain) if post.get("_paired") else max(0., float(gain)), *errors)
