"""Optional second pass for weak clue posteriors, off the recognition thread."""

from copy import copy
import time, threading
from valuation.work import obsolete, Cancelled, checkpoint
from game_rules import CARDS
from valuation.service import Evidence, supported
from valuation import scene_live
from decision.information import quote, SPARSE_QUOTE

BUY_SEEDS = (259831, 361182, 579104)
BUY_SIZE = 1792
DEADLINE = 5.0
LOT_DEADLINE = 7.0


def estimate_deltas(values):
    """Signed, equal-mass independent batch contrasts. Not a box interval."""
    from math import sqrt
    n=len(values)
    mean=sum(values)/n
    error=sqrt(sum((v-mean)**2 for v in values)/(n*(n-1))) if n>1 else None
    return mean,error


def quote_weights(results):
    """Relative weights within one route, renormalized for each offered card."""
    from math import exp
    logs = [(m or {}).get("_logEvidence") for _, _, m in results]
    if all(x is None for x in logs):
        return None
    if any(x is None for x in logs):
        raise ValueError("incompatible quote evidence")
    peak = max(logs)
    return [exp(max(-300., x - peak)) for x in logs]


def quote_stats(results, values=None):
    if values is None:
        values = paired_values(results)
    weights = quote_weights(results)
    if weights is None:
        return estimate_deltas(values)
    total = sum(weights)
    mean = sum(w*v for w,v in zip(weights,values)) / total
    # Independent-batch error of a ratio of sums. Equal weights recover
    # the ordinary batch SE, including the sample-size correction.
    n = len(weights)
    if n == 1:
        return mean, None
    scatter = sum((w*(v-mean))**2 for w,v in zip(weights,values))
    return mean, (scatter*n/(n-1))**.5 / total


def quote_batch(batch, z):
    if z is None:
        return batch
    return {k:(v, why, dict(meta or {}, _logEvidence=z))
            for k,(v,why,meta) in batch.items()}


def paired_values(results):
    raw=[(p or {}).get("pairedDelta",v) for v,_,p in results]
    caps=[(p or {}).get("_capTable") for _,_,p in results]
    def train_side(data, mask):
        weights = quote_weights(results)
        if weights is None:
            return data[mask].sum(0)
        import numpy as np
        scale = np.asarray(weights)[mask]
        scale /= scale.mean()
        return (data[mask] * scale[:, None, None]).sum(0)
    if len(raw)>=4 and all(caps):
        import numpy as np
        from decision.clue_value import cap_row
        weight,old,matrices=zip(*caps)
        data=np.stack(matrices)
        fold=np.arange(len(raw))%4
        delta=np.array(raw,float)
        for f in range(4):
            train=train_side(data, fold!=f)
            mass,amount=train[:2]
            mean=amount.sum()/mass.sum()
            child=np.divide(amount,mass,out=np.full_like(amount,mean),where=mass>1.e-10)
            test=data[fold==f,2:]
            pick=cap_row(child,test.shape[1])
            prev=cap_row(mean,test.shape[1])
            updated=(test[:,pick,np.arange(len(pick))]-test[:,prev,:]).sum(1)
            delta[fold==f]+=np.array(weight)[fold==f]*(updated-np.array(old)[fold==f])
        return delta.tolist()
    tables=[(p or {}).get("_countPolicy") for _,_,p in results]
    if len(raw)<4 or not all(tables):
        return raw
    import numpy as np
    # Keep each whole batch out of the policy fit that scores it.
    # Counts never seen in training inherit the uninformed decision.
    delta=np.zeros(len(raw))
    fold=np.arange(len(raw))%4
    for stage in tables[0]:
        data=np.stack([t[stage] for t in tables])
        for f in range(4):
            train=train_side(data, fold!=f)
            base=train.sum(1).argmax()
            pick=train.argmax(0)
            pick[~train.any(0)]=base
            test=data[fold==f]
            delta[fold==f]+=(test[:,pick,np.arange(len(pick))]-test[:,base,:]).sum(1)
    return delta.tolist()


def purchase_snapshot(base, menu, batches):
    cards = {}
    for k in menu[1]:
        results = [batch[k] for batch in batches if k in batch and batch[k][1] != SPARSE_QUOTE]
        if not results:
            continue
        ignored = False
        if (k == 3005 or 2601 <= k <= 2606) and all((m or {}).get("_withoutOutline") for _,_,m in results):
            # A separately offered simpler card can have a different number of
            # priority batches. Reuse its complete estimate, including SE.
            simple = 8001 if k == 3005 else k + 100
            alternative = [b[simple] for b in batches
                           if simple in menu[1] and simple in b and b[simple][1] != SPARSE_QUOTE]
            if not alternative:
                alternative = [(v, why, dict(m["_withoutOutline"], _logEvidence=m.get("_logEvidence")))
                               for v,why,m in results]
            if quote_stats(alternative)[0] > quote_stats(results)[0]:
                results = alternative
                ignored = True
        values = paired_values(results)
        mean,se = quote_stats(results, values)
        _,why,precision = min(results,key=lambda x:abs((x[2] or {}).get("pairedDelta",x[0])-mean))
        precision = dict(precision or {})
        if all('duplicateRisk' in (m or {}) for _,_,m in results):
            precision['duplicateRisk']=quote_stats(results,[m['duplicateRisk'] for _,_,m in results])[0]
        precision.pop("_withoutOutline",None)
        if ignored:
            precision["ignoredOutline"] = True
        precision.pop("_logEvidence",None)
        precision.pop("pairedDelta",None)
        precision.pop("_rushDelta",None)
        precision.pop("_countPolicy",None)
        precision.pop("_capTable",None)
        # Keep per-seed scenarios internal. A representative path is not
        # the published value. Aggregate each ending before displaying it.
        if precision.get("endings"):
            samples=[(m["endings"],w) for (_,_,m),w in
                     zip(results,quote_weights(results) or [1.]*len(results)) if m and m.get("endings")]
            endings=[]
            for j,part in enumerate(precision["endings"]):
                same=[(a[j],w) for a,w in samples if j<len(a) and a[j]["end"]==part["end"]]
                if not same:
                    continue
                ends=sum(a["delta"]*w for a,w in same)/sum(w for _,w in same)
                if j==0 and part["probability"] and all(m and m.get("_capTable") for _,_,m in results):
                    raw=quote_stats(results,[m["pairedDelta"] for _,_,m in results])[0]
                    ends+=(mean-raw)/part["probability"]
                endings.append(dict(end=part["end"],probability=part["probability"],
                                    delta=round(ends),batches=len(same)))
            precision["endings"]=endings
            precision["extraPaths"]=sum(int(bool(m and m.get("pathDraws")==2)) for _,_,m in results)
            precision.pop("pathDraws",None)
        # Fit count policies separately on disjoint blocks. Splitting
        # already cross-fitted scores would leak the other block's policy.
        if len(results)>=8:
            mid=len(results)//2
            precision["blockMeans"]=[round(quote_stats(block)[0],2)
                                     for block in (results[:mid],results[mid:])]
        precision.update(meanDelta=round(mean,2),batchSE=None if se is None else round(se,2),
                         batches=len(values))
        cards[k]=(max(0,round(mean)),why,precision,[round(v) for v in values])
    return dict(base, _purchase=(menu, cards))


def priority_card(menu, aggregate, fees):
    # Supplemental draws start with the first complete three-batch snapshot.
    if not fees:
        return None
    stats=[]
    for k,fee in zip(menu[1],fees):
        if fee is None or k not in aggregate:return None
        values=aggregate[k][3]
        if len(values)<3:return None
        mean,se=estimate_deltas(values)
        info=aggregate[k][2] or {}
        if info.get("batchSE") is not None:
            mean,se=info.get("meanDelta",mean),info["batchSE"]
        blocks=(aggregate[k][2] or {}).get("blockMeans",[])
        if blocks:
            se=max(se,abs(blocks[0]-blocks[1])/2)
        stats.append((mean-fee,se,k))
    def uncertainty(row):
        net,se,k=row
        alternative=max([0]+[v for v,_,j in stats if j!=k])
        gap=abs(net-alternative)
        return se/(1+gap/max(1,se))
    pick=max(stats,key=uncertainty)
    return pick[2] if uncertainty(pick)>0 else None


def stronger(a, b):
    if not b:
        return False
    if not supported(a):
        return supported(b)
    if a.get("solver") == b.get("solver") == "empirical":
        return stronger(a.get("openingDraws"), b.get("openingDraws"))
    # More samples through a less constrained fallback are not an improvement.
    if any(not set(a.get(k, ())) <= set(b.get(k, ())) for k in ("joint", "catalogueChecked")):
        return False
    return b["ess"] > a["ess"] and b.get("layouts", 0) >= a.get("layouts", 0)


class Refinement:
    def __init__(self):
        self.job = None
        self.reset()

    def reset(self):
        self.quick = None
        self.consumed = threading.Event()
        self.priced = None
        self.recovered = None
        self.menu = None
        self.accepted = None
        self.bid_retry = False
        self.key = None
        self.done = None
        self.stamp = object()
        self.started = False
        self.active = None
        self.start_time = None

    def preview(self, key, menu):
        result = self.quick
        if (result and result[0] is self.stamp and key == self.key and menu == self.menu):
            self.consumed.set()
            return result[1]

    def restore(self, key):
        # Only the numerical posterior survives a transient occlusion.
        # A fresh board must match every evidence field before reuse.
        return self.accepted if key == self.key else None

    @property
    def deadline(self):
        return LOT_DEADLINE if self.menu and self.menu[-1]=="lot" else DEADLINE

    def pending(self, key):
        # An early recommendation can trigger a real purchase. Wait until
        # the result is consumed, including the gap after the thread exits.
        if self.key != key or self.active is not self.stamp or self.stamp is None:
            return False
        if time.monotonic() - self.start_time >= self.deadline and self.done is None:
            self.stamp = None
            self.started = True
            self.done = None
            return False
        return not self.started or bool(self.job and self.job.is_alive()) or self.done is not None

    def poll(self, reader, post, key, bias):
        if post and (post.get("cellPrice") or {}).get("exact"):
            if self.key!=key or self.menu:
                self.reset()
                self.key=key
            return post
        offers = reader.audit.get("offers", [])
        from decision.menu import offer_rows, quote_ids
        rows = offer_rows(offers)
        ids = tuple(k for k, _, _ in rows)
        menu = None
        if (reader.phase in ("buy","lot") and len(ids) == len(set(ids)) == 3
                and all(k in CARDS for k in ids)
                and (not any(c.get("given") for c in offers) or reader.audit.get("second_purchase"))):
            # Price is paid only after winning. Competitor raises cannot
            # change the value of a clue or restart a pending sample.
            menu = (reader.lastRound, quote_ids(reader.phase, rows, reader.tiles), reader.reach, reader.spent or 0, reader.phase)
        if self.key != key or (menu != self.menu and (
                menu or reader.phase not in ("buy","lot") or
                (self.menu and self.menu[-1]!=reader.phase) or any(c.get("given") for c in offers))):
            self.reset()
            self.key = key
            self.menu = menu
        # A failed buy/public solve used to become permanent at the bid
        # transition. Only carry numerical evidence, never an old menu/quote.
        retry = (reader.phase == "bid" and not supported(post) and bool(reader.facts)
                 and reader.failed_evidence == key and not reader.grid_disputed)
        if retry and not self.bid_retry:
            self.reset()
            self.key = key
            self.bid_retry = True
        if (reader.phase == "bid" and not retry) or (post and post.get("cellPrice")):
            self.stamp = None
            self.done = None
            self.started = True
            return post
        recovered = self.recovered
        if recovered and recovered[0] is self.stamp and not reader.issue and not supported(post):
            self.accepted = post = recovered[1]
            reader.rush_key = None
        # If the larger solve times out, choose() falls back to this same
        # posterior. Do not repeat all three quotes on the capture thread.
        priced = self.priced
        if priced and priced[0] is self.stamp and priced[1] is post and not reader.issue:
            self.priced = None
            post.setdefault("_quotes", {}).update(priced[2])
            post.setdefault("_precision", {}).update(priced[3])
        if self.done and not reader.issue:
            if self.job and self.job.is_alive() and time.monotonic() - self.start_time < self.deadline:
                return post
            ticket, improved = self.done
            self.done = None
            if ticket is not self.stamp:
                return post
            self.stamp = None
            if improved.get("error"):
                reader.audit["refine_error"] = improved["error"]
            elif stronger(post, improved) or (post is self.accepted and improved.get("_purchase")
                    and self.recovered and self.recovered[1] is post):
                self.accepted = improved
                reader.rush_key = None
                return improved
        if (
            self.started
            or reader.issue
            or (reader.phase not in ("pub", "lot", "buy", "gift") and not retry)
            or not reader.room
            or (not reader.tiles and not menu)
            or reader.audit.get("unstable_grid")
            or reader.audit.get("unverified_rare")
            or reader.audit.get("deferred_marks")
        ):
            return post
        # Only spend more time where support is thin. Do not restart on
        # changing card prices or a new frame of the same reveal animation.
        recheck = post and post.get("tailCalibration") and reader.phase == "buy"
        # Even one category can have many position-by-label outcomes.
        # High ESS for the whole box does not guarantee stable action value.
        if any(
            c.get("id") in CARDS
            and CARDS[c["id"]]["f"] == 2
            and CARDS[c["id"]]["args"][0] == 5
            and not c.get("given") and reader.phase in ("buy", "lot")
            for c in reader.audit.get("offers", [])
        ):
            recheck = True
        stream = getattr(reader,"stream",None)
        if stream and not menu and supported(post):
            return post
        if not menu and not recheck and post and post["ess"] >= 96 and post.get("layouts", 100) >= 24:
            return post
        if self.active is not self.stamp:
            self.active = self.stamp
            self.start_time = time.monotonic()
        if self.job and self.job.is_alive():
            return post
        ticket = self.stamp
        deadline = self.deadline
        self.started = True
        evidence = Evidence.capture(
            key[0], reader.tiles, reader.facts, bias, confirmed=bool(len(key) > 4 and key[4]),
            reveal=Evidence.reveal_from_key(key), scene=Evidence.scene_from_key(key),
        )
        bank, values, model = copy(reader.bank), reader.room_values, reader.opponents
        rnd = reader.lastRound
        reach = reader.reach
        spent = reader.spent or 0
        offered = menu[1] if menu else ()
        # Public and already-purchased clues have no open menu. Use the
        # regular adaptive solve in the worker before a long full pass.
        # An actual bid already tried that solve synchronously.
        recover_early = reader.phase != "bid"
        # Work from the small, already supported first pass. No shared
        # mutable pricing caches and no purchase/alert until final consensus.
        def isolated(candidate):
            initial = {k: v for k, v in candidate.items() if not k.startswith("_")}
            if candidate.get("solver") == "empirical":
                if "openingDraws" in candidate:
                    initial["openingDraws"] = isolated(candidate["openingDraws"])
                return initial
            source = candidate["source"]
            initial["source"] = copy(source)
            initial["source"].proxies = dict(source.proxies)
            initial["source"].facts = dict(source.facts)
            initial["source"].selections = dict(source.selections)
            return initial

        initial = None
        if menu and supported(post) and ("source" in post or "openingDraws" in post) and len(post["v"]) <= 12 * 224:
            initial = isolated(post)
        started_at = self.start_time
        consumed = self.consumed

        def work():
            token = obsolete.set(lambda: ticket is not self.stamp or time.monotonic()-started_at >= deadline)
            try:
                checkpoint()
                run_batches()
            except Cancelled:
                pass
            finally:
                obsolete.reset(token)

        def run_batches():
            start = started_at
            batches = []
            groups = {}
            base = None
            size = BUY_SIZE if menu else 896
            if menu and menu[-1]=="lot" and post and post.get('solver')=='sampled-membership':
                # A conditional price DP is more expensive than a simple
                # reveal. Prefer several disjoint medium-size batches.
                size=672
            if not supported(post) and evidence.tiles and (
                evidence.facts or any("topCell" in dict(row) for row in evidence.tiles)
            ):
                size = 3584
                # An item price selected by largest footprint is checked
                # after geometry. With a grade area and a size mean, many
                # parents then vanish together. Widen the worker batch only.
                facts = dict(evidence.facts)
                if (8402 in facts and facts.keys() & {8102,8103,8104,8105}
                        and facts.keys() & {8515,8516,8518,8519}):
                    size = 5376
            try:
                def publish_preview(candidate, original):
                    candidate["_menuPhase"] = menu[-1]
                    caps = []
                    for k in offered:
                        if ticket is not self.stamp or time.monotonic() - start >= deadline:
                            return
                        cap, why = quote(bank, k, candidate, rnd, reach, spent)
                        caps.append(None if why == SPARSE_QUOTE else cap)
                    if not any(v is not None for v in caps):
                        return
                    if ticket is self.stamp:
                        self.priced = (ticket, original, dict(candidate.get("_quotes", {})),
                                       dict(candidate.get("_precision", {})))
                        self.quick = ticket, dict(caps=caps, batches=0,
                            ms=round(1000 * (time.monotonic() - start)))
                        # Give capture one frame to pick up the preview before
                        # a CPU-heavy placement loop competes with OCR.
                        consumed.wait(.08)

                try:
                    if initial is not None:
                        publish_preview(initial, post)
                    elif recover_early and size == 3584 and not supported(post) and ticket is self.stamp:
                        # This small recovery never counts as a final pricing batch.
                        probe = (
                            evidence.estimate(bank, values, model, samples=672, seed=361182)
                            if menu else evidence.estimate(bank, values, model)
                        )
                        if (supported(probe) and ticket is self.stamp
                                and time.monotonic() - start < deadline):
                            self.recovered = ticket, probe
                            if menu:
                                publish_preview(isolated(probe), probe)
                except (ValueError, ArithmeticError):
                    # Sparse preview attempts cannot veto the full-size solve.
                    pass
                seeds = BUY_SEEDS if menu else (None,)
                if not menu and not supported(post) and evidence.facts:
                    seeds = BUY_SEEDS[1:] if retry else BUY_SEEDS
                if stream and supported(post):
                    from box_stream import SIZE, SEEDS
                    size = SIZE
                    seeds = tuple(next(SEEDS) for _ in seeds)
                for seed in seeds:
                    if ticket is not self.stamp or time.monotonic() - start >= deadline:
                        return
                    options = {"seed": seed} if seed is not None else {}
                    if evidence.scene and stream and supported(post):
                        options["for_pool"] = True
                    deep = evidence.estimate(bank, values, model, samples=size, **options)
                    if stream and supported(post) and supported(deep) and deep.get("source") and ticket is self.stamp:
                        from box_stream import stream_part
                        stream.contribute(key,stream_part(deep,bank,values,evidence))
                    if options.get("for_pool"):
                        deep = scene_live.apply(bank, deep, evidence)
                    if not stronger(post, deep):
                        continue
                    if ticket is not self.stamp:
                        return
                    if menu and not supported(post) and not batches and self.recovered is None:
                        self.recovered = ticket, isolated(deep)
                    batch = {}
                    if menu:deep.update(_paired=True,_drawSeed=seed,_menuPhase=menu[-1])
                    for k in offered:
                        if ticket is not self.stamp:
                            return
                        result = quote(bank, k, deep, rnd, reach, spent)
                        if menu:
                            batch[k] = (*result, deep.get("_precision", {}).get(k))
                    if menu and all(v[1] == SPARSE_QUOTE for v in batch.values()):
                        continue
                    elapsed = time.monotonic() - start
                    if elapsed > deadline or ticket is not self.stamp:
                        return
                    if menu:
                        from box_stream import signature
                        batches=groups.setdefault(signature(deep),[])
                    batches.append(quote_batch(batch, deep.get("logEvidence")))
                    if base is None:
                        interim = self.recovered
                        if interim and interim[0] is ticket:
                            base = interim[1]
                    if base is None or stronger(base,deep):
                        base = deep
                    if menu:
                        batches=groups.get(signature(base),[])
                        if not batches:
                            continue
                    snapshot = purchase_snapshot(base, menu, batches) if menu else deep
                    snapshot["refined"] = dict(
                        ms=round(1000 * elapsed), before=post["ess"] if post else 0,
                        after=base["ess"], draws=len(base["v"]),
                        batches=len(batches), perBatch=size,
                    )
                    self.done = ticket, snapshot
                    if not menu:
                        return
                    if menu:
                        caps = [snapshot["_purchase"][1].get(k,(None,))[0] for k in offered]
                        self.quick = ticket, dict(caps=caps, batches=len(batches),
                            ms=snapshot["refined"]["ms"])
            except Cancelled:
                return
            except Exception as e:
                if ticket is self.stamp and not self.done:
                    self.done = ticket, {"error": type(e).__name__}

        self.job = threading.Thread(target=work, daemon=True, name="clue-refinement")
        self.job.start()
        return post


def matching_stream(reader):
    """An idle frame may suspend a menu, never assert a new empty board."""
    stream = reader.stream
    scope = (reader.venue, reader.hero, reader.lastRound, reader.key)
    if (not stream or reader.continuation_scope != scope or not reader.key
            or reader.collection.conflict or reader.grid_disputed
            or reader.endVotes or reader.reset_vote or reader.done):
        return None
    req = stream.request
    if req and req[1] and req[0] == (stream.match, reader.venue, reader.key):
        return req


def suspend_grid(reader):
    """Keep a verified joint solve privately until the visible key is checked."""
    if reader.grid_disputed:
        reader.suspended_grid = None
    elif (reader.p and reader.tiles and matching_stream(reader)
          and (not reader.current or reader.audit.get("unstable_grid"))):
        reader.suspended_grid = (reader.stream.match, reader.continuation_scope, reader.p)
    reader.p = reader.box = None


def resume_grid(reader, evidence):
    saved = reader.suspended_grid
    reader.suspended_grid = None
    if (not saved or not reader.current or reader.phase == "idle"
            or reader.key != evidence.key or not matching_stream(reader)
            or saved[:2] != (reader.stream.match, reader.continuation_scope)
            or not reader.stream.safe(reader) or reader.audit.get("skill_transition")
            or reader.audit.get("value_conflict") or reader.audit.get("disputed_rare")
            or reader.audit.get("round",reader.lastRound) != reader.lastRound):
        return None
    reader.audit["grid_resumed"] = True
    # Keep underlying draws. Never promote a prior menu action or quote.
    post = saved[2].copy()
    for field in ("_purchase", "_precision", "_quotes"):
        post.pop(field, None)
    return post
