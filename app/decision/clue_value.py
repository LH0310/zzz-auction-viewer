"""Wealthy information value under the displayed mean ceiling.

A historical close proxies a rival limit, not a labelled counterfactual.
Only the settlement side of the simulation sees the hidden gross.
"""
from functools import lru_cache
import numpy as np
from game_rules import CARDS, GRADES, ITEMS, WEALTHY
from valuation.work import checkpoint
from .market_policy import tick_grid
from .venue_market import close_probability


def cap_row(mean, rows):
    # reader.final_view uses the integer mean of the untrimmed distribution.
    idx = 1 + (np.rint(mean).astype(np.int64) - WEALTHY.start) // WEALTHY.increment
    return np.clip(idx, 0, rows - 1)


def payoff(post, stage):
    cache = post.setdefault("_ceiling_payoffs", {})
    if stage in cache:
        return cache[stage]
    market = post["opponents"]
    prices = tick_grid(market)
    rival = prices[1:-1]
    (own, _), (other, _) = market.curves(prices, stage, 0, post.get("_marketShock", 0))
    # A response after we take the next tick advances the auction TWO
    # ticks from the preceding rival bid. Split that survival across the
    # two intervening levels, rather than charging the same risk twice.
    reply = other.copy()
    if not np.array_equal(own,other):
        for i in range(1,len(prices)-2,2):
            reply[i:i+2] = np.sqrt(own[i+1])
    survival = np.cumprod(reply[:-1])
    marginal = np.maximum(0., survival[:-1] - survival[1:])
    # Keep the stage-specific law, modulate by observed price/gross dependence.
    # Jeffreys endpoints are not extra observations at the first or last tick.
    grid, cdf = close_probability(tuple(np.r_[0, rival]))
    mass = np.maximum(0., np.diff(cdf, axis=0))
    reference = mass.mean(axis=1, keepdims=True)
    relative = np.clip(mass / np.maximum(reference, 1e-12), .25, 4.)
    law = marginal[:, None] * (.5 + .5 * relative)
    law /= np.maximum(1e-12, law.sum(axis=0))
    v, w = post["v"], post["w"]
    # Win by outbidding the rival by one legal tick. Otherwise keep the
    # pass rebate. Subtract the same all-pass payoff from every action.
    result = np.zeros((len(prices), len(v)))
    # The grid and the gross values are identical for every rival tick.
    # Locate each interval once, preserving np.interp endpoint clamping.
    if len(grid) > 1 and len(v) >= 256:
        gross = np.clip(v, grid[0], grid[-1])
        left = np.searchsorted(grid, gross, side="right") - 1
        offset = gross - grid[left]
        spacing = np.diff(grid)
    else:
        left = None
    for i, top in enumerate(rival):
        rebate = np.maximum(0, top + WEALTHY.entry - v) // 4
        if left is None:
            prob = np.interp(v, grid, law[i])
        else:
            slope = np.empty(len(grid))
            slope[:-1] = np.diff(law[i]) / spacing
            slope[-1] = 0.
            prob = law[i, left] + slope[left] * offset
        result[i+2] = result[i+1] + w * prob * (v - prices[i+2] - rebate)
    cache[stage] = result
    return result


def past_path(game):
    """Keep only previously revealed card types, never answers, prices or seats."""
    steps = []
    for r in range(1, 5):
        for tag in ("private", "public", "won"):
            snapshot = game["stages"].get(f"{r}/{tag}", {}).get("last") or {}
            for offer in snapshot.get("offers") or ():
                k = offer.get("id")
                if offer.get("given") and k in CARDS:
                    steps.append((r, tag, k))
                    break
    return tuple(steps)


def branches(start, reach):
    from continuation import path
    remaining = 1.
    for end in range(start, 5):
        cont = path(reach)[end-1] if end < 4 else 0.
        if remaining and cont < 1:
            yield end, remaining * (1 - cont)
        remaining *= cont
        if not remaining:
            break


def groups(x):
    return np.unique(x, return_inverse=True)[1].ravel()


def bins(x, w, n):
    order = x.argsort()
    cw = np.cumsum(w[order])
    edges = x[order[np.searchsorted(cw, cw[-1] * np.arange(1, n) / n)]]
    return np.searchsorted(np.unique(edges), x)


@lru_cache(1)
def shapes():
    return np.array([a * 16 + b for _, _, a, b, _ in ITEMS] + [0])


def outline(catalogue, post, k, *, coarse_only=False):
    bank = post["source"]
    grade = GRADES[k-3001] if 3001 <= k <= 3005 else None
    mask = bank.q == GRADES.index(grade)+1 if grade else bank.v > 0
    x = catalogue.shape_value[grade][bank.ids].sum(1)
    if CARDS[k]["f"] == 7:
        cat = CARDS[k]["args"][1]
        mask = bank.c == cat
        x = catalogue.category_features(post, cat)[0]
    if coarse_only:
        return x, None
    # All geometry comes from placements that survived the actual board.
    # Joint outcomes distinguish oriented silhouettes and their positions.
    code = shapes()[bank.ids]
    at = post.get("at")
    if at is not None:
        code = code + 256 * np.where((at >= 0) & (at < 120), at+1, 0)
    visible = np.where(mask, code, 0).astype(np.int64)
    # Order independent, padded zeros do not encode hidden object count.
    signature = ((visible * 1000003 + visible**2) * visible).sum(1)
    return x, signature


def signals(catalogue, post, k):
    bank, w = post["source"], post["w"]
    if CARDS[k]["f"] == 5:
        # Select categories, not objects. A complete card observes their full
        # prices; grade-only cards see counts per category, never their IDs.
        op, draw = CARDS[k]["args"][:2]
        count = np.stack([(bank.c == i).sum(1) for i in range(1, 7)], axis=1)
        rng = np.random.default_rng(post.get("_drawSeed", 13009)+k)
        take = np.argsort(np.where(count, rng.random(count.shape), 2.),axis=1)[:,:draw]+1
        visible = (bank.c == take[:, :1])
        if draw == 2:
            visible |= bank.c == take[:, 1:2]
        if op == 4:
            amount = (visible*bank.v).sum(1)
            return bins(amount, w, 12), groups(amount)
        grade = (visible * np.array([0,1,2,20,500,2000])[bank.q]).sum(1)
        key = np.zeros(len(w), dtype=np.int64)
        for c in range(1,7):
            tally = ((bank.c==c)*visible*np.array([0,1,121,121**2,121**3,121**4])[bank.q]).sum(1)
            key = key*1000003 + tally
        return bins(grade, w, 12), groups(key)
    if k == 1001 or CARDS[k]["f"] in (3, 7):
        x, signature = outline(catalogue, post, k)
        return bins(x, w, 12), groups(signature)
    x = bank.signal(k)
    if k == 8002 or 8500 <= k < 8600:
        x = np.rint(x*100).astype(np.int64)
    # Do not collapse distinct exact answers into one quantile bin.
    return bins(x, w, 12), groups(x)


def fit(post, folds, group, prior, strength):
    w, v = post["w"], post["v"]
    width = int(group.max()) + 1
    index = folds * width + group
    def train(x):
        table = np.bincount(index, weights=x, minlength=4*width).reshape(4, width)
        return (table.sum(0)-table)[folds, group]
    mass = train(w)
    smooth = strength / max(1, post.get("layouts", post["ess"]))
    return (train(w*v) + smooth*prior) / (mass+smooth)


def future(catalogue, post, start, end, folds):
    """Simulate a common continuation policy on both arms, conditional on survival."""
    token = start, end, post.get("_menuPhase", "buy"), post.get("_drawSeed", 0)
    cache = post.setdefault("_clue_future", {})
    if token in cache:
        return cache[token]
    w, bank = post["w"], post["source"]
    prior = np.zeros(len(w), dtype=int)
    compressed = np.zeros(len(w))
    later = []
    if post["closed"]:
        later.extend(3001+i for i in range(start, min(end, 3)))
    traces = getattr(catalogue, "clue_paths", ())
    if end > start and traces and post.get("_paired"):
        rng = np.random.default_rng(token[-1] + 317*start + end)
        eligible = [trace for stop, trace in traces if stop == end]
        trace = eligible[rng.integers(len(eligible))] if eligible else ()
        for r, tag, k in trace:
            if r < start or r > end or (r == end < 4 and tag != "private"):
                continue
            if r == start and (tag == "private" or token[2] == "lot"):
                continue
            if k not in post["seen"]:
                later.append(k)
    used = []
    for k in later:
        checkpoint()
        card = CARDS[k]
        if card["f"] == 2 or card["f"] in (14, 15, 16):
            from .random_clues import candidates
            from game_rules import REVEAL_FIELDS
            op, draw = card["args"][:2]
            live = candidates(post, card["f"], op)
            rng = np.random.default_rng(token[-1]+k+len(used))
            size = draw if card["f"] == 2 else 1
            ix = np.argsort(np.where(live, rng.random(live.shape), 2.), axis=1)[:, :size]
            row = np.arange(len(w))[:, None]
            fields = REVEAL_FIELDS[op]
            visible = live[row, ix]
            code = np.zeros_like(ix)
            for field in fields:
                val = {"q": bank.q, "s": bank.a, "c": bank.c, "p": bank.ids}[field]
                code = code*512 + val[row, ix]
            x = np.where(visible, code, 0).sum(1)
            coarse = groups(x)
        else:
            if k in used and card["f"] != 5:
                continue
            if k == 1001 or card["f"] in (3,7):
                values, _ = outline(catalogue, post, k, coarse_only=True)
                coarse = bins(values, w, 12)
            else:
                coarse, _ = signals(catalogue, post, k)
        # Limit state growth. Refit from visible fields on other layouts below.
        # Compress only visible quantities. Never bin a fitted prediction
        # across folds: its training labels include other validation rows.
        compressed += coarse / max(1, int(coarse.max()))
        prior = groups(prior*(int(coarse.max())+1) + coarse)
        used.append(k)
    base = fit(post, folds, np.zeros_like(prior), 0., 1e-10)
    if used:
        # Hierarchical backoff for long paths with very sparse joint outcomes.
        if prior.max() >= 8:
            prior = bins(compressed, w, 6)
        base = fit(post, folds, prior, base, 2.)
    cache[token] = prior, base, used
    return cache[token]


def quote(catalogue, post, k, start, reach, target):
    result = policy_quote(catalogue, post, k, start, reach, target)
    if k == 3005 and post.get("sPresent") and not post.get("provenHighest"):
        # With a confirmed S, even an empty Z reveal determines the maximum.
        # Never infer S presence from a finite sample of candidate boxes.
        simple = 8001
    elif 2601 <= k <= 2606:
        from .random_clues import candidates
        if not np.array_equal(candidates(post, 2, 7), candidates(post, 2, 8)):
            return result
        simple = k + 100
    else:
        return result
    if k not in post.get("_precision", {}):
        return result
    # Share futures, payoff and hand caches, but isolate diagnostics and
    # mirror any supplemental draw for this card.
    view = dict(post, _precision={},
                _detailCard=simple if post.get("_detailCard") == k else None)
    alternative = policy_quote(catalogue, view, simple, start, reach, target)
    full = post["_precision"][k]
    coarse = view["_precision"].get(simple)
    if not coarse:
        return result
    if post.get("_paired"):
        # Selecting a winner independently per seed biases the price up.
        full["_withoutOutline"] = coarse
    elif coarse["pairedDelta"] > full["pairedDelta"]:
        post["_precision"][k] = dict(coarse, ignoredOutline=True)
        return alternative
    return result


def policy_quote(catalogue, post, k, start, reach, target):
    result = single_path(catalogue, post, k, start, reach, target)
    if post.get("_detailCard") != k or k not in post.get("_precision", {}):
        return result
    # A priority pass integrates another independent future/hand draw
    # on the same boxes. Both draws have only one vote in the batch SE.
    info = post["_precision"][k]
    if len(info["endings"])==1 and CARDS[k]["f"] not in (2,5):
        return result
    other = dict(post, _drawSeed=post.get("_drawSeed",0)+104729,
                 _reveal={}, _precision={}, _clue_future={})
    single_path(catalogue, other, k, start, reach, target)
    extra = other["_precision"].get(k)
    if not extra:
        return result
    info["pairedDelta"] = (info["pairedDelta"] + extra["pairedDelta"])/2
    if "_rushDelta" in info and "_rushDelta" in extra:
        info["_rushDelta"] = (info["_rushDelta"] + extra["_rushDelta"])/2
    for branch, second in zip(info["endings"],extra["endings"],strict=True):
        branch["delta"] = round((branch["delta"]+second["delta"])/2)
        branch["secondLater"] = second["later"]
    info["pathDraws"] = 2
    return max(0,round(info["pairedDelta"])), result[1]


def single_path(catalogue, post, k, start, reach, target):
    w, v = post["w"], post["v"]
    folds = np.arange(len(w)) // 12 % 4
    card = CARDS[k]
    reveal = card["f"] in (2, 14, 15, 16)
    if not reveal:
        coarse, exact = signals(catalogue, post, k)
        if np.unique(exact[w > 0]).size == 1 and not (post.get("_paired") and 8201<=k<=8206):
            return 0, "候选箱中读数相同，暂看不出增益"
    gain = 0.
    parts = []
    info = {}
    prepared = {}
    for end, prob in branches(start, reach):
        checkpoint()
        group, base, used = future(catalogue, post, start, end, folds)
        utility = payoff(post, end)
        if (target and post["closed"] and start < GRADES.index(target)+1 <= min(end, 3)
                or k in used and not reveal and card["f"] != 5):
            delta = 0.
        elif reveal:
            from .random_clues import evaluate
            op, count = card["args"][:2]
            delta, stats = evaluate(
                post, op, count, group, utility, folds, ITEMS, end, family=card["f"], prepared=prepared,
                free=min(end, 3) if post["closed"] and end > start else 0)
            if not info:
                info.update(stats)
        else:
            col = np.arange(len(w))
            rows = len(utility)
            # No intervening signal means both policy fits are unchanged.
            # Reprice the same actions with each ending's own payoff.
            actions = prepared.get(rows) if not used else None
            if actions is None:
                parent = group*(coarse.max()+1) + coarse
                smooth = fit(post, folds, parent, base, 2.)
                fine = groups(group*(exact.max()+1) + exact)
                updated = fit(post, folds, fine, smooth, 2.)
                actions = cap_row(updated, rows), cap_row(base, rows)
                if not used:
                    prepared[rows] = actions
            delta = (utility[actions[0], col] - utility[actions[1], col]).sum()
            if not info:
                info.update(before=round(np.sqrt(w @ ((v-base)**2))),
                            after=round(np.sqrt(w @ ((v-updated)**2))))
        if (post.get("_paired") and 8201 <= k <= 8206 and not used and
                end == start and not post["closed"]):
            # Retain sufficient statistics for rare counts across independent
            # batches. Apply the displayed ceiling to a held-out conditional mean.
            count = post["source"].signal(k).astype(int)
            table = np.stack([np.bincount(count,weights=row,minlength=121)
                              for row in (w,w*v,*utility)])
            info["_capTable"] = (prob, float(delta), table)
        if post.get("_paired") and end == start and start in (2,3):
            # Preserve the signed, unrounded ending before mixing later rounds.
            info["_rushDelta"] = float(delta)
        gain += prob * delta
        parts.append(dict(end=end, probability=prob, delta=round(delta), later=used))
    info.update(pairedDelta=float(gain), policy="meanCeiling", endings=parts)
    post.setdefault("_precision", {})[k] = info
    return max(0, round(gain)), ("本轮终拍 · 无后续线索" if start < 4 and len(parts)==1
                                and parts[0]["end"]==start else "按均值上限和后续线索估算")
