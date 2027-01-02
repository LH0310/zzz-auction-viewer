"""Score the current offers. Never choose a slot from an incomplete menu."""

from game_rules import WEALTHY, CARDS, coins, txt, reveal_fields, proven_highest
from presentation import out
from .information import quote, SPARSE_QUOTE


def second_purchase(reader, rd, rows, fee):
    """Fione may buy once more after a confirmed first-round receipt."""
    if (reader.phase != "buy" or rd != 1 or reader.hero != 11
            or fee != reader.rules.buy_price or len(rows) != 3
            or len({k for k, _, _ in rows}) != 3
            or any(k not in CARDS or price != (None if given else fee)
                   for k, price, given in rows)
            or reader.grid_disputed or reader.issue
            or any(reader.audit.get(k) for k in ("value_conflict", "unstable_grid",
                    "deferred_marks", "unverified_rare", "picker_open", "skill_transition"))):
        return False
    receipts = [k for phase, r, k in reader.book.entries if (phase, r) == ("buy", rd)]
    bought = [k for k, _, given in rows if given]
    if len(bought) != 1 or receipts != bought:
        return False
    k = bought[0]
    entry = reader.book.entries["buy", rd, k]
    if CARDS[k]["f"] == 8:
        return k in reader.facts and entry.get("amount") == reader.facts[k]
    return bool(entry.get("count") or entry.get("pictureMarks"))


def quote_ids(phase, rows, tiles=()):
    """Subsample a richer uniform draw only when the eligible pools match."""
    if (phase == "buy" and len(rows) == 3 and (sum(bool(g) for _, _, g in rows) == 1
            or (sum(bool(g) for _, _, g in rows) == 2 and any(p == 0 for _,p,_ in rows)))
            and all((price is None) == bool(g) for _, price, g in rows)):
        # Only the confirmed second-purchase path requests these quotes.
        # Keep the original slot mapping in rows for HUD and audio.
        return tuple(k for k, _, given in rows if not given)
    ids = tuple(k for k, _, _ in rows)
    if (phase != "buy" or len(ids) != 3 or len(set(ids)) != 3
            or any(k not in CARDS or given or fee is None or fee < 0 or fee % 100
                   for k, fee, given in rows)):
        return ids
    draws = {k: (fee, CARDS[k]["f"], CARDS[k]["args"][1], set(reveal_fields(k)))
             for k, fee, _ in rows if CARDS[k]["f"] in (2, 14, 15, 16)}
    # Match random_clues.candidates and Bank.evaluate. A point or region
    # does not identify the start of a known rectangle.
    known = []
    for t in tiles:
        fields = {"p"} if "itemId" in t else set()
        if t.get("w") and not t.get("region") and not t.get("dashed"):
            fields.add("s")
            fields.update(f for f in "qc" if t.get(f))
        known.append(fields)

    def covered(k):
        fee, family, n, fields = draws[k]
        for price, group, size, richer in draws.values():
            if (price != fee or group != family or size < n or not fields <= richer
                    or (size == n and fields == richer)):
                continue
            if family == 2 and any(fields <= seen and not richer <= seen for seen in known):
                continue
            return True
        return False

    return tuple(k for k in ids if k not in draws or not covered(k))


def offer_rows(offers):
    return [(c.get("id"), c.get("price"), c.get("given")) for c in offers]


def choose(bank, post, phase, r, rows, reach, spent, context=None, tiles=(), *, skip_highest=False):
    info = dict(context or {})
    menu, prices = post.get("_purchase", (None, {}))
    active = quote_ids(phase, rows, tiles)
    if phase not in ("buy","lot") or menu != (r, active, reach, spent,phase):
        prices = {}
    picks = []
    missing = []
    for j, (k, price, given) in enumerate(rows):
        if not k or sum(other == k for other, _, _ in rows) > 1:
            missing.append(str(j + 1) + " 名称")
            picks.append(
                dict(
                    slot=j + 1,
                    name="核对卡名",
                    fee=price,
                    budget=None,
                    gain=None,
                    why="暂不选择这张卡",
                    priceLabel="待确认",
                )
            )
            continue
        if phase == "buy" and given and info.get("secondPurchase"):
            picks.append(dict(slot=j+1, name=txt(k), fee=None, budget=None, gain=None,
                              purchased=True, dominated=True, priceLabel="已购", why="已计入本次估值"))
            continue
        if k not in active:
            picks.append(dict(slot=j+1, name=txt(k), fee=price, budget=None, gain=None,
                              dominated=True, priceLabel="同价已覆盖", why="同价另有卡能看到全部这些信息"))
            continue
        if skip_highest and k == 8001 and not given:
            # This is a menu decision, not a learned answer or a new box weight.
            budget, why = 0, "本局出现过 Z 级专属卡，最高品质预计为 Z，建议省下卡费"
            precision, caps = dict(offerInferred=True), []
        elif k in prices:
            budget, why, precision, caps = prices[k]
        elif prices:
            budget, why, precision, caps = 0, SPARSE_QUOTE, None, []
        else:
            budget, why = quote(bank, k, post, r, reach, spent)
            precision = post.get("_precision", {}).get(k)
            caps = []
        if precision and ("_countPolicy" in precision or "_capTable" in precision):
            precision = {k:v for k,v in precision.items() if not k.startswith("_")}
        hint = (
            "上限 " + format(budget, ",")
            if budget
            else ("收益未检出" if precision else "样本不足" if "样本不足" in why else "暂无增益")
        )
        if precision and precision.get("oneItem") and budget:
            drop = precision["before"] - precision["after"]
            if drop > 0:
                why = f"估值误差降 {drop:,} · 预计增收 {budget:,}"
        if precision and precision.get("jointDraw") and budget:
            count=precision["jointDraw"]
            outcomes=precision.get("outcomes")
            method=f"{outcomes} 种组合" if outcomes else "不重复抽取"
            if "hitRare" in precision:
                method+=f" · 至少一件 S 及以上约 {precision['hitRare']:.1%}"
            why=f"{count} 件合看 · {method} · 模型估计增收 {budget:,} 币"
        if precision and precision.get("ignoredOutline") and budget:
            why = ("已有 S，按有无 Z 判断最高品质" if k == 3005 else "仅用品质和品类") + f" · 模型估计增收 {budget:,} 币"
        if precision and precision.get("offerInferred"):
            hint = "预计重复 · 跳过"
        elif precision and not budget and not precision.get("known"):
            drop = precision.get("before", 0) - precision.get("after", 0)
            hint = "暂不建议付费"
            if drop > 0:
                why = f"估值误差降 {drop:,} · 未测出增收"
            elif not precision.get("sameGrade"):
                why = "未测出稳定的额外竞拍收益"
        if precision and precision.get("sameGrade"):
            hint = "品质已推得 " + precision["sameGrade"]
        if precision and precision.get("duplicateRisk", 0) >= .01:
            why = f"抽中已知信息约 {precision['duplicateRisk']:.1%} · {why}"
        if price is None or (price == 0 and phase != "buy") or price % 100:
            missing.append(str(j + 1) + " 价格")
            price = None
        picks.append(
            dict(
                slot=j + 1,
                name=txt(k),
                fee=price,
                budget=None if why == SPARSE_QUOTE else budget,
                gain=budget - price if price is not None and why != SPARSE_QUOTE else None,
                why=why,
                precision=precision,
                priceLabel=hint,
                batchCaps=caps,
            )
        )
    info["cards"] = picks
    picks = [c for c in picks if not c.get("dominated")]
    if any(c.get("why") == SPARSE_QUOTE for c in picks):
        return partial_prices(out("read", "", "", **info))
    if missing:
        clear = [c for c in picks if c["gain"] is not None]
        best = max(clear, key=lambda c: c["gain"], default=None)
        note = "待核对第 " + "、".join(missing)
        if len(missing) == 1 and missing[0].endswith("价格"):
            card = info["cards"][int(missing[0][0]) - 1]
            note = "第 " + str(card["slot"]) + " 张价格待核对 · " + card["priceLabel"]
        msg = (
            "已读卡中第 " + str(best["slot"]) + " 张有余量"
            if best and best["gain"] > 0
            else "已读卡暂不跟价"
        )
        if not clear:
            msg = "核对卡名与价格"
        info["partial"] = True
        return out("read", msg, note, **info)
    best = max(picks, key=lambda x: x["gain"])
    if best["gain"] <= 0:
        explain = next((c for c in picks if c["name"] == "全箱最高品质" and post.get("tail")), best)
        why = (
            explain["why"]
            + " · 第 "
            + str(explain["slot"])
            + " 张"
            + explain["priceLabel"]
            + "，现价 "
            + coins(explain["fee"])
        )
        return out("pass", "跳过本轮" if phase == "buy" else "不跟线索价", why, **info)
    if phase == "lot":
        info["lotOffer"] = best["fee"]
        info["lotLimit"] = best["budget"]
        reason = "按钮 " + coins(best["fee"]) + " · 上限 " + coins(best["budget"]) + " · 领拍勿加"
    else:
        reason = best["name"] + " · 价格 " + coins(best["fee"]) + "。"
    return out(
        "go",
        ("选第 " if phase == "buy" else "竞拍第 ") + str(best["slot"]) + " 张",
        reason,
        slot=best["slot"],
        **info,
    )


def information_hint(rows, price, facts, closed, received, tiles=(), *, skip_highest=False):
    """Rank equal-price private offers by coverage, without estimating profit."""
    from game_rules import CARDS, GRADES, reveal_fields

    if (len(rows) != 3 or len({k for k, _, _ in rows}) != 3
            or any(k not in CARDS or (given and price != 0)
                   or (not given and fee != price) for k, fee, given in rows)):
        return {}

    active = quote_ids("buy", rows, tiles)
    def rank(k):
        if k not in active:
            return 0, "同价另有卡能看到全部这些信息"
        if k == 8001 and skip_highest:
            return 0, "已见 Z 级专属卡，预计重复"
        if k == 8001 and proven_highest(facts, tiles):
            return 0, "最高品质已确定"
        if k in facts or (k in received and CARDS[k]["f"] != 2):
            return 0, "已有这条线索"
        for i, grade in enumerate(GRADES):
            count, total, mean = 8202+i, 8301+i, 8500+i
            shape, area = 3001+i, 8101+i
            if k not in (count, total, mean, shape, area):
                continue
            if (facts.get(count) == 0 or facts.get(total) == 0 or facts.get(mean) == 0
                    or GRADES.index(facts.get(8001, "Z")) < i):
                return 0, "已排除该品质"
            if grade in closed and k in (count, shape, area):
                return 0, "该品质轮廓已读全"
            if k in (count, total, mean):
                known = {count, total, mean}.intersection(facts)
                if grade in closed:
                    known.add(count)
                if len(known) >= 2:
                    return 0, "已有件数或价格可推算"
                if k == count and mean in known:
                    return 100, "件数配合已有均价可算小计"
                if k == mean and count in known:
                    return 100, "均价配合已知件数可算小计"
                if total in known:
                    return 10, "该品质小计已知"
                if k == total:
                    return 55+10*i, "直接查明该品质总价"
            return 30+10*i, "补充该品质的分布"
        if k == 8002:
            return 110, "结合占格约束整箱货值"
        if k in (1001, 1002, 8201):
            return 85, "缩小整箱可能的摆法范围"
        if k in (8401, 8402):
            return 78, "直接查明单件价值"
        if 8306 <= k <= 8311:
            return 70, "直接查明品类总价"
        if 8509 <= k <= 8514 and (8306,8311,8307,8308,8309,8310)[k-8509] in facts:
            return 10, "该品类小计已知"
        if CARDS[k]["f"] == 2:
            fields = reveal_fields(k)
            return (k % 100) * (len(fields)+1)*2, "随机抽取，可能重复"
        if CARDS[k]["f"] in (14, 16):
            return 60+5*len(reveal_fields(k)), "定位高品质或高价藏品"
        return 40, "补充未知信息"

    picks, scores = [], []
    for j, (k, fee, given) in enumerate(rows, 1):
        if given:
            scores.append(-1)
            picks.append(dict(slot=j, name=txt(k), fee=None, priceLabel="已购",
                              purchased=True, dominated=True, gain=None, budget=None, why="已获得"))
            continue
        score, why = rank(k)
        scores.append(score)
        picks.append(dict(slot=j, name=txt(k), fee=fee, priceLabel="收益未定",
                          gain=None, budget=None, why=why))
    best = picks[scores.index(max(scores))]
    if max(scores) <= 0:
        return dict(cards=picks, title="建议跳过本轮", reason="三张卡均无新增信息")
    return dict(cards=picks, slot=best["slot"], title=f"选卡参考 · 第 {best['slot']} 张",
                reason=best["name"]+" · "+best["why"]+" · 收益未定")


def partial_prices(view):
    """Quote supported slots independently, never imply a full-menu winner."""
    cards = [c for c in view["cards"] if not c.get("dominated")]
    clear = [c for c in cards if c.get("gain") is not None]
    best = max(clear, key=lambda c: c["gain"], default=None)
    for field in ("slot","lotOffer","lotLimit","partialSlot"):
        view.pop(field,None)
    view.update(mode="read",partial=True,refining=True,readOnly=True,
                partialPrices=True,title="正在补算线索价值",reason="样本不足 · 暂无可用报价")
    if view.get("menuSeconds")==0:
        view.update(title="等待切换",reason="倒计时结束，暂不操作")
    elif best:
        title = f"已报价 {len(clear)}/{len(cards)} · 暂无余量"
        if best["gain"] > 0:
            view["partialSlot"]=best["slot"]
            title=f"已报价中第 {best['slot']} 张暂优"
        view.update(title=title,reason="其余待核 · 仅比较已报价卡")
    return view


def split_leader(cards, best):
    """Confirm a strong paid lead within one accumulated worker update."""
    if any(c["samples"] < 4 for c in cards):
        return False
    if any(c["samples"] < 8 for c in cards):
        # With only two or three draws per half, avoid committing to
        # a near tie even when the two halves happen to agree.
        if any(c is not best and c["gain"] > .6*best["gain"] for c in cards):
            return False
    for half in (0, 1):
        gains = []
        for c in cards:
            values = c["batchCaps"]
            mid = len(values)//2
            part = values[mid:] if half else values[:mid]
            gains.append((sum(part)/len(part) - c["fee"], c["slot"]))
        lead, slot = max(gains)
        runner = max((v for v, i in gains if i != slot), default=0)
        if slot != best["slot"] or lead < max(0, runner) + best["fee"]:
            return False
    return True


class MenuAdvice:
    """Use current economic evidence. Never lock a slot or count repeated frames."""
    def __init__(self):
        self.key=None
        self.start=None
        self.pair=None
        self.candidate=None

    def apply(self, view, evidence, now):
        view.pop("buyOptions",None)
        previous,self.pair=self.pair,None
        cards=[c for c in view.get("cards") or () if not c.get("dominated")]
        if any(c.get("priceLabel") == "样本不足" for c in cards):
            self.candidate=None
            return partial_prices(view)
        if not cards or view.get("partial") or any(c.get("gain") is None for c in cards):
            self.candidate=None
            return view
        key=(view["phase"],view.get("round"),tuple(c["name"] for c in cards))
        if key!=self.key:
            self.key,self.start=key,now
            self.tick=None
        seconds=view.get("menuSeconds")
        # When the clock is hidden label the elapsed-time fallback as a
        # current choice. Never pretend a deadline was read from pixels.
        if seconds is not None:
            self.tick=(seconds,now)
        if self.tick:
            last,at=self.tick
            # Missing OCR cannot move a late decision back to early.
            # A confirmed auction extension can. Never invent a clock value.
            final=last>0 and (last<=4 or (seconds is None and now-at>=last-4))
        else:
            final=view.get("menuElapsed",now-self.start)>=15
        from refine import estimate_deltas
        for c in cards:
            caps=c.get("batchCaps",[])
            n=len(caps)
            c["samples"]=n
            if n:
                mu,se=estimate_deltas(caps)
                c["budget"]=max(0,round(mu))
                c["gain"]=c["budget"]-c["fee"]
                c["priceLabel"]=f"估值 {c['budget']:,}"
                c["meanDelta"]=round(mu)
                if se is not None:
                    c["standardError"]=round(se)
                    blocks=(c.get("precision") or {}).get("blockMeans",[])
                    if not blocks and n>=8:
                        blocks=[estimate_deltas(part)[0] for part in (caps[:n//2],caps[n//2:])]
                    spread=max(blocks)-min(blocks) if blocks else 0
                    radius=max(2*se,spread)
                    c["estimateRange"]=[max(0,round(mu-radius)),max(0,round(mu+radius))]
                    c["valueStable"]=bool(n>=16 and blocks and radius<=max(500,.15*c["budget"]))
                    c["blockGap"]=round(spread)
        best=max(cards,key=lambda c:c["gain"])
        enough=all(c["samples"]>=3 or (c.get("precision") or {}).get("offerInferred") for c in cards)
        for c in cards:
            if (c.get("precision") or {}).get("offerInferred"):
                c["estimateRange"]=[0,0]
        certain=enough and best["estimateRange"][0]>best["fee"]
        passed=enough and all(c["estimateRange"][1]<=c["fee"] for c in cards)
        close=sorted(c["slot"] for c in cards if enough and c["gain"]>0
                     and c["estimateRange"][1]-c["fee"]>=best["estimateRange"][0]-best["fee"]
                     and c["estimateRange"][0]>c["fee"])
        # A worker may deliver many batches in one frame. Use two disjoint
        # halves only when the lower bound covers twice the cost.
        split = (view["phase"]=="buy" and not final and seconds!=0 and certain
                 and best["estimateRange"][0] >= 2*best["fee"]
                 and not view.get("secondPurchase") and best["fee"]==WEALTHY.buy_price
                 and split_leader(cards, best))
        tied=certain and len(close)>1 and not (split and all(
            c is best or best["gain"]-c["gain"] >= max(best["fee"], .25*best["gain"],
                2*((best.get("standardError") or 0)+(c.get("standardError") or 0)))
            for c in cards))
        view["clueConsensus"]=dict(n=best["samples"],late=final,clear=(certain and not tied) or passed,
                                   close=close if tied else [],
                                   fallback=seconds is None)
        # A transient confidence crossing must not trigger a purchase cue.
        # Count distinct growing batches, never repeated display frames.
        checking=False
        if view["phase"]=="buy" and certain and not tied and not final and seconds!=0:
            identity=(key,evidence,tuple(c["fee"] for c in cards),best["slot"])
            n=best["samples"]
            prior=self.candidate
            if not prior or prior[0]!=identity or n<prior[1]:
                self.candidate=identity,n
            exact=all(c["estimateRange"][0]==c["estimateRange"][1] for c in cards)
            # Require a large margin even against the runner-up upper
            # bound and agreement in every independent batch.
            floor = best["estimateRange"][0] - best["fee"]
            unanimous = (best["fee"]==WEALTHY.buy_price and not view.get("secondPurchase")
                         and 3 <= n < 8 and floor >= best["fee"]
                         and all(c["samples"]==n and (c is best or
                                 floor >= c["estimateRange"][1]-c["fee"]+best["fee"])
                                 for c in cards)
                         and all(best["batchCaps"][j]-best["fee"] >= best["fee"]+
                                 max([0]+[c["batchCaps"][j]-c["fee"] for c in cards if c is not best])
                                 for j in range(n)))
            checking=not (split or unanimous or exact or best.get("valueStable")) and (n<6 or n==self.candidate[1])
            if checking:
                view["clueConsensus"].update(clear=False,confirming=True)
        else:
            self.candidate=None
        options=()
        comparable=False
        if view["phase"]=="buy" and tied and not final:
            # Only recommend the two highest net gains. Require both lower
            # bounds above cost and independent new samples for BOTH slots.
            top=sorted(cards,key=lambda c:(-c["gain"],c["slot"]))[:2]
            # Wide uncertainty alone does not make a much lower gain a
            # substitute. Bound the spread by 15% of the leading net gain.
            comparable=(all(c["slot"] in close for c in top)
                        and 100*top[1]["gain"]>=85*best["gain"])
            if comparable:
                top.sort(key=lambda c:c["slot"])
                slots=tuple(c["slot"] for c in top)
                token=(key,evidence,slots,tuple(c["fee"] for c in cards))
                counts=tuple(c["samples"] for c in top)
                if previous and previous[0]==token and all(n>=m for n,m in zip(counts,previous[2])):
                    first=previous[1]
                else:
                    first=counts
                self.pair=token,first,counts
                if min(counts)>=6 and all(n>m for n,m in zip(counts,first)):
                    options=slots
        for field in ("slot","lotOffer","lotLimit"):
            view.pop(field,None)
        if seconds==0 or (seconds is None and self.tick and self.tick[0]==0):
            view.update(mode="read",title="等待切换",reason="倒计时结束，暂不操作")
        elif (view["phase"]=="lot" and enough and not certain and not passed
              and any(c["estimateRange"][0]<=c["fee"]<c["estimateRange"][1] for c in cards)):
            # Report the current preference and its signed net, even as the
            # estimate crosses zero. Avoid turning noise into an imperative.
            view.update(mode="read",title="收益未定",lotUncertain=True,
                        reason=f"第 {best['slot']} 张暂估净增 {best['gain']:+,} 币",
                        tentativeSlot=best["slot"],tentativeNet=best["gain"])
        elif options:
            view.update(mode="go",buyOptions=list(options),
                        title=f"第 {options[0]}、{options[1]} 张任选其一",
                        reason="预计净增 "+" · ".join(f"{c['slot']}号 {c['gain']:,}" for c in top))
        elif comparable:
            view.update(mode="read",title="收益接近 · 复核中",reason="正在比较各张线索的净收益")
        elif (view["phase"]=="buy" and not final and enough and best["gain"]>0
              and (checking or tied or not certain)):
            note="复核中" if checking or tied else "收益未定"
            view.update(mode="read",title=f"第 {best['slot']} 张暂优",
                        reason=f"{note} · 暂估净增 {best['gain']:,} 币")
        elif tied and not final:
            names="、".join(map(str,close))
            view.update(mode="read",title=f"第 {names} 张收益接近",
                        reason=f"均值得买 · 第 {best['slot']} 张暂估净增 {best['gain']:,} 币")
        elif (certain or final) and best["gain"]>0:
            slot=best["slot"]
            lot=view["phase"]=="lot"
            note=" · 收益接近" if tied else " · 误差较大" if not certain else ""
            view.update(mode="go",slot=slot,title=("竞拍" if lot else "选")+f"第 {slot} 张",
                        reason=f"预计净增 {best['gain']:,} 币"+note)
            if lot:
                view.update(lotOffer=best["fee"],lotLimit=best["budget"])
        elif passed or final:
            view.update(mode="pass",title="跳过本轮" if view["phase"]=="buy" else "不跟线索价",
                        reason="当前估值未覆盖成本" if passed else "按当前期望收益判断 · 仍有不确定性")
        else:
            view.update(mode="read",title="暂观望" if enough else "正在复核线索",
                        reason=f"第 {best['slot']} 张 · 暂估净增 {best['gain']:+,} 币")
        return view


def free_scenarios(evidence, rows, rd, reach, spent, rooms):
    """Keep each room's samples, opponent prior and quotes completely local."""
    from game_rules import VENUES
    from valuation.bank import Bank
    from valuation.service import supported
    from decision.opponents import Ledger
    results = {}
    for room in rooms:
        bank = Bank(room=room)
        post = evidence.estimate(bank, (), Ledger(VENUES[room]).before(''), recover=False)
        if not supported(post):
            continue
        remaining = [(i, row) for i, row in enumerate(rows, 1) if not row[2]]
        view = choose(bank, post, "buy", rd, [row for _, row in remaining], reach, spent)
        if view.get("partial"):
            continue
        gains = {i: c["gain"] for (i, _), c in zip(remaining, view["cards"])
                 if c.get("gain") is not None}
        if gains:
            best = max(gains, key=gains.get)
            results[room] = dict(slot=best if gains[best] > 0 else None, gains=gains)
    return results
