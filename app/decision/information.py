"""Conditional value of buying a clue; the posterior remains the source of draws."""

from valuation.work import checkpoint
import numpy as np
from game_rules import CATS, rules_for, CARDS, ITEMS, GRADES, START, STEP
from continuation import path
from valuation.posterior import highest_breakdown


SPARSE_QUOTE = "可行样本不足，暂不为随机线索报价"


def quote(catalogue, k, p, round_no=4, reach=None, spent=0):
    """Marginal decision value, conditional on the later free skill observations."""
    rules_for(p)
    seen = p.get("seen", ())
    if k in seen:
        return 0, "这条数字已知"
    # The mean is rounded to cents. Even at 120 items, the rounding
    # interval contains at most one catalogue subtotal (50-coin units).
    for i in range(2, len(GRADES)):
        total, mean = 8301 + i, 8500 + i
        if k not in (total, mean):
            continue
        grade = GRADES[i]
        complete = grade in p.get("closed", ()) and grade not in p.get("regions", ())
        if (complete or 8202 + i in seen) and (mean if k == total else total) in seen:
            p.setdefault("_precision", {})[k] = dict(known=True)
            return 0, "已知件数和价格，可直接算出"
    if p.get("cellPrice"):
        if p["cellPrice"]["exact"]:
            return 0, "全箱货值已由均价确定"
        return 0, "只有格数分布，暂不为额外线索报价"
    cache = p.setdefault("_quotes", {})
    key = (k, round_no, reach, spent, p.get("_menuPhase", "buy"))
    if key not in cache:
        cache[key] = _quote(catalogue, k, p, round_no, reach, spent)
    return cache[key]


def _quote(catalogue, k, p, round_no, reach, spent):
    if 8306 <= k <= 8311 or 8509 <= k <= 8514:
        from valuation.service import CATEGORY_PRICES
        category = CATS[CARDS[k]["args"][2]-1]
        total, mean = CATEGORY_PRICES[category]
        counts = dict(p.get("categoryCounts", ()))
        if (category in counts or category in p.get("completeCategories", ())):
            if counts.get(category) == 0 or (total if k==mean else mean) in p.get("seen", ()):
                p.setdefault("_precision", {})[k] = dict(known=True)
                return 0, category + "件数和价格已知，可直接算出"
    if k in range(7001, 7007):
        category = CATS[CARDS[k]["args"][1]-1]
        if category in p.get("completeCategories", ()):
            p.setdefault("_precision", {})[k] = dict(known=True)
            return 0, category + "轮廓已完整揭示"
    if k == 8001 and p.get("provenHighest"):
        grade = p["provenHighest"]
        p.setdefault("_precision", {})[k] = dict(sameGrade=grade, known=True)
        return 0, f"已确定最高品质为 {grade} 级"
    if p.get("solver") == "empirical":
        if "openingDraws" not in p:
            return 0, "暂无可用物品组合"
        draws = p["openingDraws"]
        for field in ("_paired", "_drawSeed", "_menuPhase", "_detailCard"):
            if field in p:
                draws[field] = p[field]
        result = _quote(catalogue, k, draws, round_no, reach, spent)
        if "_precision" in draws:
            p["_precision"] = draws["_precision"]
        return result
    bank = p["source"]
    closed = p["closed"]
    w = p["w"]
    v = p["v"]
    # These are exact consequences of a complete grade reveal.
    target = next(
        (g for j, g in enumerate(GRADES) if k in (3001 + j, 8202 + j) or (j and k == 8101 + j)), None
    )
    if target and target in closed and (target not in p.get("regions", ()) or 8102 <= k <= 8105):
        return 0, target + " 级轮廓已读全，可直接算出"

    def buckets(x, size=9):
        order = x.argsort()
        cw = np.cumsum(w[order])
        cw[-1] = 1.0
        cut = np.unique(x[order[np.searchsorted(cw, np.arange(1, size) / size)]])
        # Split *after* the mass at the first observed value, even for binary clues.
        return np.searchsorted(cut, x).astype(np.int64)

    def outline(i):
        grade = GRADES[i] if i is not None else None
        if grade not in bank.proxies:
            bank.proxies[grade] = catalogue.shape_value[grade][bank.ids].sum(1)
        return bank.proxies[grade]

    f = CARDS[k]["f"]
    random_card = f == 2
    tied = f in (14, 15, 16)
    reveal = random_card or tied
    if random_card and (p["ess"] < 24 or p.get("layouts", p["ess"]) < 12):
        return 0, SPARSE_QUOTE
    from game_rules import WEALTHY
    if rules_for(p) == WEALTHY and p.get("opponents") is not None:
        from .clue_value import quote as ceiling_quote
        from .linked_prices import for_purchase, MODE
        view = for_purchase(p)
        result = ceiling_quote(catalogue, view, k, round_no, reach, target)
        if p.get("boxLaw") and k in p.get("_precision", {}):
            p["_precision"][k].update(priceLink="learned", trainingBoxes=p["boxLaw"])
            return result[0], result[1] + " · 自动学习"
        if view is not p and k in view.get("_precision", {}):
            info = dict(view["_precision"][k], priceLink=MODE)
            p.setdefault("_precision", {})[k] = info
            return result[0], result[1] + " · 价格联动"
        return result
    x = (
        np.zeros_like(v)
        if reveal
        else outline(None)
        if k == 1001
        else outline(k - 3001)
        if 3001 <= k <= 3005
        else bank.signal(k)
    )
    category = catalogue.category_features(p, CARDS[k]["args"][1]) if CARDS[k]["f"] == 7 else ()
    pooled = (p.get("_paired") and not closed and rules_for(p)==WEALTHY
              and 8201<=k<=8206 and p.get("opponents") is not None)
    if (
        not pooled and not reveal
        and np.unique(x[w > 0]).size <= 1
        and all(np.unique(y[w > 0]).size <= 1 for y in category)
    ):
        if k == 8001:
            return 0, "当前可行样本的最高品质均为 " + GRADES[int(x[w > 0][0]) - 1]
        return 0, "候选箱中读数相同，暂看不出增益"
    op = CARDS[k]["args"][0]

    # Never bucket a catalogue ID by its numerical order. An item is a
    # categorical observation, and a shape retains its orientation.
    def categorical(y):
        return np.unique(y, return_inverse=True)[1].reshape(-1)

    signals = [categorical(x) if f in (14, 15, 16) or k == 8001 else buckets(x)]
    if category:
        signals = [buckets(y) for y in category] + signals
        signals.append(categorical(signals[0] * 10 + signals[4]))
    # Compare with passing at the previous auction tick. The amount
    # paid so far is sunk in both arms; a new card is charged separately.
    learned = p.get("opponents") is not None
    if not learned:
        prices = np.arange(START, 420001, STEP)
        rival = np.where(prices > START, prices - STEP, 0)
        returns = np.maximum(0, rival[:, None] - v[None, :]) // 4
        utility = w[None, :] * (v[None, :] - prices[:, None] - returns)
    else:
        utility = None
    # Select a buy/pass threshold on the other folds. Never split price
    # siblings of a layout across folds, even for random-reveal signals.
    folds = (np.arange(len(v)) // (12 if "layouts" in p else 1)) % 4

    def value(group, measure=False):
        inv = group
        n = int(inv.max()) + 1
        group_id = folds * n + inv
        mass = np.bincount(group_id, weights=w, minlength=4 * n).reshape(4, n)
        total = np.bincount(group_id, weights=w * v, minlength=4 * n).reshape(4, n)
        train = mass.sum(0) - mass
        sums = total.sum(0) - total
        parent = (sums.sum(1) / np.maximum(1e-12, train.sum(1)))[:, None]
        # Sparse subgroups borrow two placements from the training prior.
        smooth = 2.0 / max(1, p.get("layouts", p["ess"]))
        cap = (sums + smooth * parent) / (train + smooth)
        if measure:
            pred = cap[folds, inv]
            return float(np.sqrt(w @ ((v - pred) ** 2)))
        # Taking a lot forfeits any overbid rebate. Learn the decision
        # from other folds and score the selected action on held-out rows.
        u = np.empty((len(utility), 4 * n))
        for i, row in enumerate(utility):
            if not i % 16: checkpoint()
            u[i] = np.bincount(group_id, weights=row, minlength=4 * n)
        u = u.reshape(len(utility), 4, n)
        uplifts = u.sum(1, keepdims=True) - u
        prior = uplifts.sum(2, keepdims=True) / np.maximum(1e-12, train.sum(1)[None, :, None])
        if learned:
            chosen = (uplifts + smooth * prior).argmax(0)
            return float(np.take_along_axis(u, chosen[None, :, :], axis=0).sum())
        accept = (uplifts + smooth * prior) > 0
        return (u * accept).sum() / len(prices)

    deltas = {}

    def delta(future, stage=4, free=0):
        checkpoint()
        nonlocal utility
        # Keep the number of future states small enough to support joint
        # observations. The exact known/redundant cases are handled separately.
        token = (stage if learned else 0, free, future.tobytes())
        if token not in deltas:
            if learned:
                from decision.strategies import opportunity

                utility = opportunity(p, stage)
            group = buckets(future, 5)
            if reveal:
                from decision.random_clues import evaluate

                amount, info = evaluate(
                    p,
                    op,
                    CARDS[k]["args"][1],
                    group,
                    utility,
                    folds,
                    ITEMS,
                    stage,
                    family=f,
                    free=free,
                )
                if not free or k not in p.get("_precision", {}):
                    p.setdefault("_precision", {})[k] = info
                deltas[token] = amount
            else:
                base = value(group)
                best = max(value(group * (int(sig.max()) + 1) + sig) for sig in signals)
                deltas[token] = best - base if p.get("_paired") else max(0.0, best - base)
        return deltas[token]

    empty = np.zeros(len(v), dtype=np.int64)
    # Separate prediction quality from simulated money gained. Report a
    # fixed predictor, without selecting a best error on held-out data.
    if not reveal:
        before, after = value(empty, True), value(signals[0], True)
        p.setdefault("_precision", {})[k] = dict(before=round(before), after=round(after))
    reason = ""
    immediate = None
    if learned:
        later = empty
        prob = 1.0
        gain = 0.0
        for i in range(max(1, round_no), 5):
            chance = path(reach)[i - 1] if i < 4 else 0.0
            if prob and chance < 1:
                if pooled:
                    from decision.strategies import opportunity
                    # Integrate every observed count, including rare tails.
                    # Each column holds the same strategies with and without
                    # the disclosure, evaluated against identical boxes.
                    u=opportunity(p,max(2,i))
                    counts=x.astype(int)
                    matrix=np.stack([np.bincount(counts,weights=row,minlength=121) for row in u])
                    info=p["_precision"][k].setdefault("_countPolicy",{})
                    stage=max(2,i)
                    # Deduplication in opportunity can reorder or merge rows
                    # differently on each draw. Restore the fixed price order.
                    matrix=matrix[p["_policyRows"][stage]]
                    info[stage]=info.get(stage,0)+prob*(1-chance)*matrix
                branch = delta(later, max(2, i), min(i, 3) if closed and i > round_no else 0)
                if i == round_no:
                    immediate = branch
                gain += prob * (1 - chance) * branch
            prob *= chance
            if closed and i < 3:
                later = later + outline(i)
                if GRADES[i] == target:
                    reason = target + " 级预计第 " + str(i + 1) + " 轮免费揭示"
                    break
        if not reason:
            reason = "按实局接价和终拍策略估算"
    else:
        gain = immediate = delta(empty)
        if closed and round_no <= 2:
            later = empty
            prob = 1.0
            gain = 0.0
            for i in range(round_no, 3):
                chance = path(reach)[i - 1]
                gain += prob * (1 - chance) * delta(later, free=i if i > round_no else 0)
                prob *= chance
                later = later + outline(i)
                if GRADES[i] == target:
                    reason = target + " 级预计第 " + str(i + 1) + " 轮免费揭示"
                    break
            else:
                gain += prob * delta(later, free=3)
                reason = "已考虑后续免费轮廓"
    # Complete cards also contain the exact scalar projections. Compare on
    # the same decision branches and do not add correlated signals.
    for projection in {14002: (8001, 8106, 8401), 15003: (8402,)}.get(k, ()):
        projected = quote(catalogue, projection, p, round_no, reach, spent)[0]
        gain = max(gain, projected)
        if immediate is not None and p.get("_paired"):
            other = p.get("_precision", {}).get(projection, {}).get("_rushDelta")
            if other is None and projected:
                immediate = None
            else:
                immediate = max(immediate, max(0, int(other or 0)))
    if k == 14002:
        reason = "含最高品质、单价、品类和轮廓"
    if p.get("_paired"):
        detail = p.setdefault("_precision", {}).setdefault(k, {})
        detail["pairedDelta"] = float(gain)
        if immediate is not None and round_no in (2,3):
            detail["_rushDelta"] = float(immediate)
    amount = max(0,int(gain))
    if f == 7:
        reason = "按品类、轮廓尺寸和已知品质估价"
    if not amount and not target:
        reason = "未测出额外竞价收益"
    if reveal:
        stats = p.get("_precision", {}).get(k, {})
        if random_card:
            available = stats.get("available", 0)
            reason = f"有未知目标约 {available:.1%}"
            if closed and round_no < 3 and op in (1, 2, 3):
                reason += " · 已扣后续免费揭示"
            if not amount:
                reason += " · 未测出增益"
            if stats.get("sameGrade"):
                reason = "候选结果均为 " + stats["sameGrade"] + " 级 · 品质没有新增信息"
            elif stats.get("jointDraw"):
                drop = stats["before"] - stats["after"]
                reason = f"{stats['jointDraw']} 件合看 · " + (
                    f"误差降 {drop:,}" if drop > 0 else "未见误差下降"
                )

        elif f == 15:
            reason = f"最多格 · 抽到 A 约 {stats.get('hitA', 0):.1%}"
        elif f == 14:
            reason = "最高品质并列按件平均"
        else:
            reason = "最高价值并列按件平均"
    if reason and target and "免费" in reason:
        until = GRADES.index(target)
        chance = float(np.prod(path(reach)[round_no - 1 : until]))
        reason += f" · 提前终拍 {1 - chance:.0%}"
    if k == 8001 and p.get("tail"):
        probs = highest_breakdown(p)
        likely = max(probs, key=probs.get)
        reason = f"仅尾部 {p['tail']} 格未定，最高为 {likely} 约 {100 * probs[likely]:.1f}%"
    return max(0, amount), reason or ("很少改变是否跟价" if amount < 1000 else "有机会改变跟价决定")
