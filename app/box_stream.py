"""Incremental box marginal. Only immutable price snapshots cross into the HUD.

Pool comparable size-mean proposals by relative evidence, other estimates by
batch. Never treat a lucky high ESS or 12 sibling draws as extra layouts.
Keep item-level queries on the matching joint posterior, not on a price CDF.
"""

import multiprocessing as mp
import os
import threading
import time
from collections import Counter, deque
from math import exp, isfinite
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import copy
from itertools import count

import numpy as np

from valuation.posterior import quantiles
from presentation import PriceAxis
from game_rules import NEWCOMER_RULES, WEALTHY
from valuation.calibrate import pooled_price
from valuation import scene_live
from valuation.service import supported
from valuation.ordered import PartitionLimit, SearchExhausted
from valuation.work import Cancelled, checkpoint, obsolete

SIZE = 896
SEEDS = count(3000001, 7919)


class BatchRecovery:
    """Explore other full budgets after a dry run, without changing admission.

    The larger problem can exceed the exact membership workspace, while
    a smaller one can lack layouts. Keep fresh seeds at both resolutions.
    This state belongs to one request and never crosses an evidence change.
    """
    def __init__(self, base):
        self.base = base
        self.trials = 0
        self.budgets = Counter()

    def choose(self, current, streak):
        if streak < 4:
            return current
        high = max(4 * SIZE, current)
        choices = (high, max(SIZE, high//2), self.base, SIZE)
        budget = choices[self.trials % len(choices)]
        self.trials += 1
        self.budgets[budget] += 1
        return budget


def sampling_warning(info, stats):
    """Label a weak bid preview while independent evidence is still missing."""
    progress = info.get("progress") or {}
    n = progress.get("batches", 0)
    if n >= 4 and (progress.get("maxBatchShare") or 0) > .65:
        return "单批权重过高，报价暂估"
    if (not n and stats.get("completed", 0) >= 6 and not stats.get("selectedMerged")
            and stats.get("rejected", 0) >= 5):
        return "新样本不足，仍为初估"
    if (n and not progress.get("stable") and stats.get("rejectionStreak",0) >= 6
            and (info.get("ess", 100) < 32 or info.get("layouts", 100) < 12)):
        return "可用布局不足，报价暂估"


def stream_budget(evidence, room=None):
    """Dense boards with two grade counts and overlapping means lose most layouts."""
    # A fully outlined C/B prefix plus a hidden category mean can leave
    # fewer than five effective layouts at 896. Preserve the quick solve.
    if (room == NEWCOMER_RULES.name and evidence.closed == "CB" and evidence.tiles
            and any(8509 <= k <= 8514 for k, _ in evidence.facts)
            and all(dict(t).get("w") and dict(t).get("q") for t in evidence.tiles)
            and len(evidence.facts) < 4):
        return 2 * SIZE
    if (len(evidence.facts) >= 3 and any(not dict(t).get("w") for t in evidence.tiles)):
        from valuation.constraints import Plan
        if Plan(dict(evidence.facts)).crossed:
            return 3584
    if len(evidence.tiles) < 30 or len(evidence.facts) < 4:
        return SIZE
    from game_rules import CARDS
    fields = [CARDS[k]["args"][:2] for k, _ in evidence.facts if k in CARDS]
    if fields.count([1, 2]) >= 2 and [5, 5] in fields and [5, 2] in fields:
        return 7168
    return SIZE


def opening_budget(evidence, room):
    # A small pilot can survive on a handful of ordered layouts even when
    # independent full batches all need the grouped price solver.
    # Only the paired category path freezes the solver in Bank.estimate.
    # Retain low-latency previews for the other independently sampled paths.
    if (room == WEALTHY.name and not evidence.closed and evidence.tiles
            and sum(8509 <= k <= 8514 for k, _ in evidence.facts) >= 2):
        return stream_budget(evidence, room)
    return 224


def opening_depth(evidence, depth, elapsed):
    # Without any evidence the first solve races only for a price preview.
    # Avoid queuing a full pool of large jobs cancelled at menu entry.
    # Keep one independent full-size backup and lift the cap on timeout.
    if not evidence.facts and not evidence.tiles and not evidence.closed and elapsed < 1.5:
        return min(depth, 2)
    if not evidence.facts and evidence.closed == "C" and elapsed < .65:
        return min(depth, 3)
    if elapsed < 1.5 and any(k == 8515 for k, _ in evidence.facts):
        return min(depth, 2)
    return depth


def first_budget(evidence, room, seed):
    # Both hosts must reproduce the same batch from the seed alone.
    base = stream_budget(evidence, room)
    if len(evidence.facts) >= 3 and seed % 2:
        return max(base, 3584)
    return base


def menu_pair(menu, priority, split):
    """Two independent full-size solves. Keep one draw per card plus a
    supplemental draw for the uncertain decision. No duplicated posteriors.
    Slow menus spread quoting across both workers, never shrink a solve.
    """
    cards = menu[1]
    if priority not in cards:
        priority = None
    if not split or len(cards) < 2:
        return menu, (menu[0], (priority,), *menu[2:]) if priority else None
    # Two normal cards plus the boundary card become 2+2, not 3+1.
    # Both jobs have independent seeds even for the common card.
    if priority:
        others = tuple(k for k in cards if k != priority)
        first = (priority, *others[1::2])
        second = (priority, *others[::2])
    else:
        first, second = cards[::2], cards[1::2]
    return (menu[0], first, *menu[2:]), (menu[0], second, *menu[2:])


def signature(p):
    solver = p.get("solver")
    if "logEvidence" in p:
        solver = str(solver) + "/mass-" + p["sizeGuide"]["sampler"]
    return (
        "E/" + str(solver) if p.get("empirical") else solver,
        bool(p.get("ordered")),
        tuple(p.get("completeCategories", ())),
        p.get("categoryWeighted"),
        tuple(sorted(p.get("joint", ()))),
        tuple(sorted(p.get("catalogueChecked", ()))),
        bool(p.get("approxCategory")),
        bool(p.get("coarse")),
        bool(p.get("correction")),
        bool(p.get("tailCalibration") or p.get("tailIdentity")),
        bool(p.get("randomGrades")),
        bool(p.get("gradeGuide")),
        bool(p.get("priorInfo")),
    )


def extract(p):
    w = p["w"]
    positive = w > 0
    prob = w[positive].astype(float)
    prob /= prob.sum()
    layouts = w.reshape(-1, 12).sum(axis=1)
    layouts /= layouts.sum()
    result = (
        signature(p),
        p["v"][positive].copy(),
        prob,
        max(float(prob @ prob), 1 / p["ess"]),
        max(float(layouts @ layouts), 1 / p["layouts"]),
        p["source"].n[:, positive].astype(np.uint8),
    )

    if "_control" in p:
        result += (p["_control"][positive], p["hybridKind"])
        if p.get("preference"):
            result += (p["preference"],)
    if "logEvidence" in p:
        result += ({"logEvidence": p["logEvidence"]},)
    return result


def evidence_mass(part):
    if isinstance(part[-1], dict) and "logEvidence" in part[-1]:
        return part[-1]["logEvidence"]
    return None


def stream_part(p, bank, values, evidence):
    # On an open board with intersecting constraints, a valid batch
    # may have too few independent layouts to enable the historical tilt
    # on its own. Apply the same transform before combining, keeping the
    # joint item/quote posterior immutable. Never cross a solver boundary.
    if p.get("solver") == "empirical":
        # Never attach simulated grade counts to historical gross prices.
        n = len(p["v"])
        return (signature(p), p["v"], p["w"], 1/n, 1/n, np.zeros((5, n), np.uint8))
    if (not hasattr(bank, "empirical_prior") and not evidence.closed and len(values)>=3 and not p.get("priorInfo")
            and not p.get("gradeGuide") and p.get("completeCategories")
            and evidence.facts and not p.get("correction") and not p.get("tailCalibration")):
        from valuation.calibrate import price_prior
        candidate = dict(p)
        candidate.pop("scanHits", None)
        price_prior(bank,candidate,values,component=True)
        if candidate.get("priorInfo"):
            if "_control" in p:
                base=dict(p,w=p["_control"])
                base.pop("scanHits",None)
                base["q"]=quantiles(base["v"],base["w"],(.1,.25,.5,.9))
                price_prior(bank,base,values,component=True)
                candidate["_control"]=base["w"]
            return extract(candidate)
    return extract(p)


_plan = None


_floor = _boost = _live_menu = None


def publish_menu(shared, generation, menu):
    # Single writer. Invalidate before changing fields, publish the tag last.
    shared[0] = 0
    if not isinstance(menu, tuple) or len(menu) != 5:
        return
    rnd, cards, reach, spent, phase = menu
    if phase not in ("buy", "lot") or not 1 <= len(cards) <= 3 or len(reach) != 3:
        return
    shared[1:] = [rnd, spent, int(phase == "lot"), *reach, *cards, *([0]*(3-len(cards)))]
    shared[0] = generation


def current_menu(generation):
    if _live_menu is None or _live_menu[0] != generation:
        return
    rnd, spent, lot, *fields = _live_menu[1:]
    if _live_menu[0] == generation and generation == epoch.value:
        return (int(rnd), tuple(int(k) for k in fields[3:] if k),
                tuple(fields[:3]), int(spent), "lot" if lot else "buy")

_fast = 0


def init_worker(generation, plan=None, floor=None, boost=None, fast=0, shared=None, live_menu=None):
    if shared:
        from valuation.accelerator import connect
        connect(shared)
    global _floor, _boost, _fast
    _floor, _boost, _fast = floor, boost, 0
    global epoch, _plan, _live_menu
    _live_menu = live_menu
    epoch = generation
    _plan = plan
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
        if plan:
            from worker_schedule import install

            slot = install(plan)
            if slot in (0, 1) and fast and not plan[2].value:
                _fast = fast


def timed_sample(job, seed, size):
    """One receipt per worker completion, including unsuccessful estimates."""
    started, cpu = time.perf_counter(), time.process_time()
    # Worker processes handle one job at a time. Count results actually consumed,
    # independently of the GPU service readiness and optional DLL availability.
    from valuation import accelerator, placement
    gpu, native = accelerator.gpu_calls, placement.native_batches
    timing = {}
    boosted = bool(_fast and _boost.value and _plan and not _plan[2].value)
    if boosted:
        from worker_schedule import configure
        if not configure("split", _fast):
            _plan[2].value = 1
            boosted = False
    try:
        result = sample(job, seed, size, timing, compact=True)
    finally:
        if boosted and _plan and not configure("split", _plan[0][1]):
            _plan[2].value = 1
    timing.update(gpuWeightCalls=accelerator.gpu_calls-gpu,
                  nativeBatches=placement.native_batches-native)
    timing.update(worker=time.perf_counter()-started, cpu=time.process_time()-cpu, fastJobs=int(boosted))
    return result, timing


def sample(job, seed, size, timing=None, *, compact=False):
    global _plan
    if _plan and _plan[2].value:
        from worker_schedule import configure

        configure("baseline", _plan[0][2])
        _plan = None
    generation, evidence, bank, values, model, menu = job
    # A menu change retires card work, but not the identical box solve.
    token = obsolete.set(lambda: generation < _floor.value if _floor is not None
                         else generation != epoch.value)
    try:
        checkpoint()
        start = time.perf_counter()
        try:
            room = getattr(bank, "room", None)
            # Only stream jobs carrying a frozen request can use component
            # gates. First and recovery solves must stand on their own.
            wealthy = (room == WEALTHY.name and getattr(bank, "stream_signature", None)
                       and hasattr(bank, "empirical_prior") and menu not in ("first", "recover"))
            pooled = pooled_price.set(bool(wealthy) or (
                not menu and getattr(evidence, "closed", "") == "CB" and room == NEWCOMER_RULES.name))
            try:
                # Keep raw v129 weights in the pool. A card needs its own
                # item-resolved calibrated copy, not a price-only marginal.
                pooled_scene = getattr(evidence, "scene", "") and menu not in ("first", "recover")
                opts = {"for_pool": True} if pooled_scene else {}
                if getattr(evidence, "confirmed", False) and hasattr(bank, "layout"):
                    # Stream jobs keep their exact sample budget. A failed
                    # confirmed pass may retry that budget on the physical route.
                    bank = copy(bank)
                    bank.stream_retry = True
                p = evidence.estimate(bank, values, model, size, seed=seed, recover=False, **opts)
            finally:
                pooled_price.reset(pooled)
        finally:
            if timing is not None:timing["infer"] = time.perf_counter()-start
        if timing is not None and p and p.get("v") is not None:
            timing["candidates"]=len(p["v"])
        if menu == "first" and supported(p):
            return p
        if timing is not None and p and not supported(p):
            timing["lowSupport"] = 1
            timing["lowEss"] = int(p.get("ess",0) < 10)
            timing["lowLayouts"] = int(p.get("layouts",100) < 5)
        if not supported(p) or p.get("cellPrice") or ("source" not in p and p.get("solver") != "empirical"):
            return None
        checkpoint()
        if menu == "recover":
            return p
        expected = getattr(bank, "stream_signature", None)
        if compact and wealthy and expected[-1] and not p.get("priorInfo"):
            # No stream_part fallback for banks with an empirical model.
            # A rejection receipt carries no posterior or menu draws.
            return (signature(p),), {}
        part = stream_part(p,bank,values,evidence)
        quotes = {}
        quote_generation = generation
        # A price-only solve can finish after the cards appear. Only attach
        # the live menu to an identical evidence pool with identical gates.
        if (compact and timing is not None and menu is None and _floor is not None
                and generation >= _floor.value and generation != epoch.value
                and not (room == NEWCOMER_RULES.name and getattr(evidence, "closed", "") == "CB")):
            quote_generation = epoch.value
            menu = current_menu(quote_generation)
            checkpoint()
            if menu:
                timing["quoteGeneration"] = quote_generation
        if menu:
            if expected and route_check(part[0], expected, evidence.reveal.categories)[1]:
                # Preserve the original batch for rejection accounting. Its
                # quotes cannot be used under this request, even on a carry.
                return part, quotes
            from decision.information import quote, SPARSE_QUOTE

            if pooled_scene:
                p = scene_live.apply(bank, p, evidence)
            rnd, cards, reach, spent, _ = menu
            start = time.perf_counter()
            quote_token = obsolete.set(lambda: quote_generation != epoch.value)
            p.update(_paired=True,_drawSeed=seed,_menuPhase=menu[-1],_detailCard=cards[0] if len(cards)==1 else None)
            try:
                for k in cards:
                    checkpoint()
                    result = quote(bank, k, p, rnd, reach, spent)
                    if result[1] != SPARSE_QUOTE:
                        quotes[k] = (*result, p.get("_precision", {}).get(k))
            except (ValueError, ArithmeticError, Cancelled):
                quotes.clear()
            finally:
                obsolete.reset(quote_token)
                if timing is not None:timing["quote"] = time.perf_counter()-start
            checkpoint()
        return part, quotes
    except PartitionLimit as exc:
        if menu == "first" and seed == 259831:
            return {"pendingGrid": str(exc)}
        return None
    except SearchExhausted:
        # A miss is not a completed first quote. Keep other seeds alive and
        # let the pool escalate the next budget exactly as for low ESS.
        return None
    except ValueError as exc:
        if menu == "first" and seed == 259831:
            return {"invalid": str(exc)}
        return None
    except (Cancelled, ArithmeticError):
        return None
    finally:
        obsolete.reset(token)


def combine(v, w):
    prices, index = np.unique(v, return_inverse=True)
    return prices, np.bincount(index.ravel(), weights=w)


def marginal(v, w, room, model):
    w = w / w.sum()
    return dict(
        v=v, w=w, room=room, opponents=model, q=quantiles(v, w, (0.1, 0.25, 0.5, 0.9))
    )


def metrics(box):
    q = box["q"]
    return np.array([q[0], q[2], q[3], box["v"] @ box["w"]])


def close(a, b):
    return np.all(abs(a - b) <= [100000, 50000, 100000, 50000])


class Mixture:
    def __init__(self, room, model):
        self.room, self.model = room, model
        self.halves = [None, None]
        self.controls = [None,None]
        self.kinds=Counter()
        self.preference = None
        self.preference_delta = 0
        self.preference_count = 0
        self.incoming = [[], []]
        self.empirical = False
        self.recent = deque(maxlen=16)
        self.count = self.streak = self.draws = 0
        self.squares = np.zeros(2)
        self.mass = self.mass2 = 0.
        self.peak = None
        self.previous = None

    def effective(self):
        return self.mass**2 / self.squares

    def _relative(self, z):
        # Rescale the accumulated unnormalised measures, including unpublished
        # parts and matched controls, when a new log-mass maximum arrives.
        if z is None:
            if self.peak is not None:
                raise ValueError("missing batch evidence")
            return 1.
        if not isfinite(z) or (self.count and self.peak is None):
            raise ValueError("incompatible batch evidence")
        if self.peak is None:
            self.peak = z
        if z <= self.peak:
            return exp(max(-300., z - self.peak))
        factor = exp(max(-300., self.peak - z))
        self.peak = z
        self.mass *= factor
        self.mass2 *= factor**2
        self.squares *= factor**2
        self.preference_delta *= factor
        for side, parts in enumerate(self.incoming):
            h = self.halves[side]
            if h is not None:
                self.halves[side] = h[0], h[1]*factor
            if self.controls[side] is not None:
                self.controls[side] *= factor
            parts[:] = [(v, w*factor, c*factor if c is not None else None) for v,w,c in parts]
        self.recent = deque(((v,w*factor,c) for v,w,c in self.recent), maxlen=16)
        return 1.

    def add(self, part, size=SIZE):
        _, v, w, draw_sq, layout_sq, counts = part[:6]
        z = evidence_mass(part)
        weight = self._relative(z)
        if z is not None:
            part = part[:-1]
            w = w * weight
        self.mass += weight
        self.mass2 += weight**2
        control,kind=part[6:8] or (None,None)
        if control is not None and z is not None:control=control*weight
        if len(part) == 9:
            self.preference = part[8]
            self.preference_delta += weight * (part[8]["proposed"] - part[8]["base"])
            self.preference_count += 1
        if kind:self.kinds[kind]+=1
        self.draws += size
        self.empirical = part[0][0] == "empirical"
        if not self.empirical:
            self.recent.append((v, w, counts))
        self.squares += np.array([draw_sq, layout_sq]) * weight**2
        side = self.count % 2
        # Sort each half only once per publication, not once per result.
        self.incoming[side].append((v, w, control))
        self.count += 1

    def filter_counts(self, old, new):
        # Reuse only nested count constraints on an otherwise identical board.
        if self.empirical or old.key[:2] != new.key[:2] or old.key[3:] != new.key[3:]:
            return
        before, after = set(old.facts), set(new.facts)
        if not before < after or not all(8202 <= k <= 8206 for k, _ in after - before):
            return
        values, weights = [], []
        for v, w, counts in self.recent:
            mask = np.ones(len(v), bool)
            for k, n in after - before:
                mask &= counts[k - 8202] == n
            values.append(v[mask])
            weights.append(w[mask])
        if not weights:
            return
        v, w = np.concatenate(values), np.concatenate(weights)
        if w.sum() and w.sum() ** 2 >= 120 * float(w @ w):
            # A preview only. Do not count old draws as independent new batches.
            preview = marginal(*combine(v, w), self.room, self.model)
            return scene_live.apply(self.room, preview, new, marginal=True)

    def snapshot(self, evidence=None):
        if self.count < 2:
            return
        for side, parts in enumerate(self.incoming):
            if parts:
                if self.halves[side] is not None:
                    parts.insert(0, (*self.halves[side],self.controls[side]))
                values,mass,_=zip(*parts)
                v=np.concatenate(values)
                w=np.concatenate(mass)
                if self.kinds:
                    prices,ix=np.unique(v,return_inverse=True)
                    self.halves[side]=(prices,np.bincount(ix.ravel(),weights=w))
                    self.controls[side]=np.bincount(ix.ravel(),weights=np.concatenate([b if c is None else c for _,b,c in parts]))
                else:
                    self.halves[side] = combine(v,w)
                parts.clear()
        v, w = map(np.concatenate, zip(*self.halves))
        if self.kinds:
            prices,ix=np.unique(v,return_inverse=True)
            box=marginal(prices,np.bincount(ix.ravel(),weights=w),self.room,self.model)
            controls=np.concatenate([h[1] if c is None else c for c,h in zip(self.controls,self.halves)])
            box["_control"]=np.bincount(ix.ravel(),weights=controls)/controls.sum()
            box["hybridKind"] = ("stream" if self.kinds["residual"] else
                                 "joint_only" if self.kinds["joint_only"] else "unchanged")
            box["hybridBatches"]=dict(self.kinds)
        else:
            box = marginal(*combine(v, w), self.room, self.model)
        ess, layouts = np.rint(self.effective()).astype(int)
        if self.empirical:
            # Multiple batches serve independent card quotes, but gross
            # still has only one observation per historical box.
            ess = layouts = round(1 / self.squares[0] * self.count)
        box.update(ess=int(ess), layouts=int(layouts))
        if not self.empirical and getattr(evidence, "scene", ""):
            # Halves stay unmodified across publications and peer arrivals.
            box = scene_live.apply(self.room, box, evidence, marginal=True)
        current = metrics(box)
        stable = (
            self.previous is not None
            and self.count >= 6
            and (self.peak is None or self.mass**2/self.mass2 >= 4)
            and box["layouts"] >= 150
            and close(current, self.previous)
        )
        if stable:
            halves = [marginal(*h, self.room, self.model) for h in self.halves]
            if box.get("sceneTail"):
                halves = [scene_live.apply(self.room, h, evidence, marginal=True) for h in halves]
            left, right = map(metrics, halves)
            stable = close(left, right)
        self.streak = self.streak + 1 if stable else 0
        self.previous = current
        box.update(
            progress=dict(
                batches=self.count, stable=self.streak >= 3, draws=self.draws
            ),
        )
        if self.peak is not None:
            box["progress"].update(weightESS=round(self.mass**2/self.mass2, 2),
                                   maxBatchShare=round(1/self.mass, 5))
        if self.kinds:
            box["progress"]["hybridBatches"] = box["hybridBatches"]
        if self.preference:
            delta = self.preference_delta / self.mass
            live = float(box["v"] @ box["w"])
            base = live - delta if self.preference["mode"] == "on" else live
            box["preference"] = dict(mode=self.preference["mode"], batches=self.count,
                                     changed=self.preference_count, base=round(base),
                                     proposed=round(base + delta))
        return box


def alternate_price_route(actual, sig):
    """A full worker can succeed where the pilot needed groups, or vice versa.
    Preserve the entire evidence and calibration suffix. Each sampler keeps
    its own weights, mass normalization, replication gate and card quotes.
    """
    if actual[1] == sig[1] or actual[2:] != sig[2:]:
        return False
    if str(sig[0]).startswith("E/") and not str(actual[0]).startswith("E/"):
        return False
    physical, grouped = (actual, sig) if actual[1] else (sig, actual)
    solver = str(physical[0]).removeprefix("E/").split("/mass-")[0]
    return (grouped[0] in ("joint-groups", "E/joint-groups")
            and solver in ("importance", "conditional", "sampled-membership",
                           "joint-categories", "joint-projection"))


def route_check(actual, sig, categories):
    """Shared by quote workers and final admission. Always recheck on receipt."""
    if alternate_price_route(actual, sig):
        return False, None
    # The small first solve may have fallen back to visible items only.
    # Only the exact skill disclosure on this evidence can supersede it.
    recovery = (not sig[2] and sig[3] is None and bool(actual[2])
                and actual[2] == categories and str(actual[0]).split("/mass-")[0] == str(sig[0]).split("/mass-")[0]
                and type(actual[3]) is bool)
    if (actual[1] != sig[1] or actual[4:-1] != sig[4:-1]
            or (actual[2] != sig[2] and not recovery)):
        return recovery, "evidence_or_calibration"
    if not recovery and actual[3]!=sig[3] and not (sig[2] and {actual[3],sig[3]}=={True,False}):
        return recovery, "category_scope"
    if actual[-1]<sig[-1]:
        return recovery, "missing_prior"
    return recovery, None


def requires_pool_gate(sig):
    return sig[-1] or str(sig[0]).startswith("E/")


def final_quote(row, rnd):
    """Project one independent draw to its already simulated current ending."""
    cap, why, detail = row
    if detail is not None and not isinstance(detail, dict):
        return None
    if not detail or "_rushDelta" not in detail:
        # Deterministic zero information has no future-dependent utility.
        return row if cap == 0 and (not detail or detail.get("known")) else None
    delta = detail["_rushDelta"]
    if not isinstance(delta, (int, float)) or not np.isfinite(delta):
        return None
    info = dict(detail, pairedDelta=delta)
    if "endings" in info:
        if not isinstance(info["endings"], list) or not info["endings"]:
            return None
        first = info["endings"][0]
        if not isinstance(first, dict) or first.get("end") != rnd or not first.get("probability"):
            return None
        info["endings"] = [dict(first, probability=1., delta=round(delta))]
    if "_capTable" in info:
        # Cross-fit the immediate policy again with unit branch weight.
        info["_capTable"] = (1., delta, info["_capTable"][2])
    if "_countPolicy" in info:
        return None
    if "_withoutOutline" in info:
        coarse = info["_withoutOutline"]
        if not isinstance(coarse, dict) or "_withoutOutline" in coarse or "_rushDelta" not in coarse:
            return None
        simple = final_quote((cap, why, coarse), rnd)
        if simple is None:
            return None
        info["_withoutOutline"] = simple[2]
    suffix = " · 自动学习" if info.get("priceLink") == "learned" else (
        " · 价格联动" if info.get("priceLink") else "")
    return max(0,round(delta)), "本轮终拍 · 无后续线索"+suffix, info


def resume_quotes(old, menu, quotes):
    # The caller owns a single evidence key, venue and solver signature.
    if not old or not menu or old[:2] != menu[:2] or old[3:] != menu[3:]:
        return {}
    if old == menu:
        return quotes
    rnd = menu[0]
    if rnd not in (2,3) or menu[-1] != "buy":
        return {}
    from continuation import path
    if path(menu[2])[rnd-1] != 0 or path(old[2])[rnd-1] == 1:
        return {}
    result = {}
    for route, batches in quotes.items():
        for batch in batches:
            projected = {k:v for k,row in batch.items()
                         if (v := final_quote(row, rnd)) is not None}
            if projected:
                result.setdefault(route, []).append(projected)
    return result


def publish_quotes(box, menu, quotes):
    if not menu or len(quotes) < 3 or not any(
            sum(k in b for b in quotes) >= 3 for k in menu[1]):
        return
    from refine import purchase_snapshot
    _, prices = purchase_snapshot({}, menu, quotes)["_purchase"]
    prices = {k:v for k,v in prices.items() if len(v[3]) >= 3}
    if prices:
        box["_purchase"] = (menu, prices)
    return prices


class Routes:
    """Separate posteriors and menu draws for each solver and weighting mode."""
    def __init__(self, sig, room, model, categories=()):
        self.categories = tuple(categories)
        self.sig, self.room, self.model = sig, room, model
        self.pools = {}
        self.selected = None
        self.saved_menu = None
        self.saved_quotes = {}
        self.reset_menu()

    def reset_menu(self, menu=None):
        # A rush animation temporarily removes all offers. Suspend only the
        # last menu within this pool. Never expose old actions on that frame.
        if menu and isinstance(menu, tuple):
            self.quotes = resume_quotes(self.saved_menu, menu, self.saved_quotes)
            self.saved_menu, self.saved_quotes = menu, self.quotes
        else:
            self.quotes = {}
        self.resumed = {route:len(rows) for route,rows in self.quotes.items()}
        self.accepted = Counter()
        self.reasons = Counter()
        self.rejection_streak = self.peak_rejections = 0
        self.switches = 0

    def reject(self, reason):
        self.reasons[reason] += 1
        self.rejection_streak += 1
        self.peak_rejections = max(self.peak_rejections, self.rejection_streak)

    def add(self, part, batch, budget):
        actual, sig = part[0], self.sig
        recovery, reason = route_check(actual, sig, self.categories)
        if reason:
            self.reject(reason)
            return False
        if len(part) == 1:
            self.reject("incomplete_receipt")
            return False
        self.rejection_streak = 0
        if actual not in self.pools:
            self.pools[actual]=Mixture(self.room,self.model)
        pool=self.pools[actual]
        pool.add(part,budget)
        self.accepted[actual]+=1
        if batch:
            from refine import quote_batch
            self.quotes.setdefault(actual,[]).append(quote_batch(batch, evidence_mass(part)))
        if pool.count<2 or (requires_pool_gate(actual) and np.any(pool.effective() < (32,12))):
            return True
        ready = pool.count >= 4 and np.all(pool.effective() >= (48,16))
        if (recovery or alternate_price_route(actual, sig)) and not ready:
            return True
        if self.selected is None:
            self.selected=actual
        elif self.selected!=actual:
            old=self.selected
            # Prefer the intended likelihood once replicated. Do not
            # oscillate on the next fallback or transfer its samples.
            def rank(key):
                # Prefer replicated E transfer to an accidental early
                # fallback on the same solver. Never combine their draws.
                empirical = (self.room == WEALTHY.name and
                             str(key[0]).startswith("E/") and
                             str(key[0])[2:].split("/mass-")[0] == str(self.sig[0]).removeprefix("E/").split("/mass-")[0])
                return (key[1], bool(key[2]), bool(key[3]),
                        key[-1], empirical, "/mass-" in str(key[0]))
            if rank(actual) > rank(old) and ready:
                # Two equally calibrated solvers may differ only in which
                # one won the first-frame race. Do not replace a stronger
                # pool on that preference alone. True evidence upgrades
                # (coverage, ordering or calibration) keep their own gates.
                if (actual[1:] == old[1:] and str(actual[0]).startswith("E/")
                        and str(old[0]).startswith("E/")
                        and ("/mass-" in str(actual[0])) == ("/mass-" in str(old[0]))):
                    previous = self.pools[old]
                    if (np.any(pool.effective() < previous.effective())
                            or pool.mass**2 / pool.mass2 < previous.mass**2 / previous.mass2):
                        return True
                self.selected=actual
                self.switches+=1
        return True

    def report(self):
        return dict(merged=sum(self.accepted.values()),rejected=sum(self.reasons.values()),
                    rejectionStreak=self.rejection_streak,peakRejections=self.peak_rejections,
                    categoryRecovered=bool(self.selected and self.selected[2] and not self.sig[2]),
                    rejectionReasons=dict(self.reasons),routeSwitches=self.switches,
                    selectedMerged=self.accepted[self.selected],
                    routes=[dict(solver=k[0],weighted=k[3],prior=k[-1],active=k==self.selected,
                                 merged=self.accepted[k],total=v.count,
                                 quotes=len(self.quotes.get(k,())))
                            for k,v in self.pools.items()])


def rates(costs, merged_cpu, routes, seconds):
    # Per evidence epoch. Candidate values can be correlated. ESS is net gain
    # on the selected route, excluding peer contributions and reused pools.
    if seconds<=0:return {}
    out={}
    if costs["candidates"]:
        out["samplesPerSec"]=round(costs["candidates"]/seconds,2)
    key=routes.selected
    if key is not None and not routes.pools[key].empirical and ("gain",key) in merged_cpu:
        out["effectivePerSec"]=round(max(0.,merged_cpu["gain",key])/seconds,2)
    return out


def cost_report(costs, merged_cpu, routes, running):
    # Cumulative within this epoch. Queue includes pickling and pool dispatch.
    out = {k+"Ms":round(costs[k]*1000, 2) for k in
           ("infer","quote","worker","cpu","queueAndTransfer","merge","publish")}
    if routes.selected is not None and costs["cpu"] > 0:
        gain = float(merged_cpu["gain",routes.selected])
        out.update(workerEssGain=round(gain,2),essPerCpuSecond=round(gain/costs["cpu"],2))
    out.update(gpuWeightCalls=costs["gpuWeightCalls"], nativeBatches=costs["nativeBatches"],
               inFlight=running, carriedJobs=costs["carriedJobs"], carriedQuotes=costs["carriedQuotes"], fastJobs=costs["fastJobs"],
               selectedCpuMs=round(merged_cpu[routes.selected]*1000, 2))
    out.update(lowEss=costs["lowEss"], lowLayouts=costs["lowLayouts"])
    return out


def desktop_stream(native):
    from adaptive import preferences
    return Stream(profile_path=native/"sampling.json", prefs=preferences(native/"preferences.json"))


class Stream:
    """One owner thread. Never wait for a process on the recognition path."""

    def __init__(self, workers=None, *, schedule=None, profile_path=None, prefs=None):
        from worker_schedule import Capacity, available, topology

        self.ctx = mp.get_context("spawn")
        self.plan = None
        self.transition = False
        self.boost = self.ctx.RawValue("i", 0)
        self.floor = self.ctx.RawValue("q", 0)
        self.fast = 0
        self.gpu=None
        self.adaptive=None
        self.schedule=schedule or os.getenv("AUCTION_SAMPLER","adaptive" if os.name=="nt" else "baseline")
        if self.schedule=="adaptive" and workers is None:
            from adaptive import Adaptive,detect
            self.adaptive=Adaptive(detect(),profile_path)
            self.set_policy(prefs or {})
            workers=self.adaptive.device.maximum
        self.cool_until = 0.0
        self.next_check = 0.0
        cpus = (
            topology()
            if workers is None and self.schedule in ("auto", "split", "efficient")
            else None
        )
        self.last_spike = None
        if self.adaptive:
            mask=self.adaptive.device.mask
            if mask:
                self.plan=((mask,mask,0),self.ctx.Value("i",0),self.ctx.RawValue("i",0))
        elif cpus and available():
            if self.schedule == "efficient":
                # Two physical P cores at most. Do not expand the worker pool.
                if os.getenv("AUCTION_BORROW", "1") == "1":
                    first = cpus[0] & -cpus[0]
                    rest = cpus[0] ^ first
                    self.fast = first | (rest & -rest)
                cpus = (cpus[1], cpus[1], cpus[2])
            self.plan = (cpus, self.ctx.Value("i", 0), self.ctx.RawValue("i", 0))
            self.control = Capacity(self.schedule == "efficient")
            workers = 12 if self.schedule == "efficient" else 16
        else:
            self.schedule = "baseline"
        self.workers = workers if self.adaptive else min(workers or 8, max(1, (os.cpu_count() or 2) - 2))
        self.target = self.workers
        self.bidding = False
        self.slow = 0
        self.stats = self.fees = None
        self.epoch = self.ctx.RawValue("q", 0)
        self.live_menu = self.ctx.RawArray("d", 10)
        self.request = self.latest = self.error = None
        self.extra = deque(maxlen=8)
        self.match = 0
        self.bounds = None
        self.last = self.changed = 0
        self.wake = threading.Event()
        self.peer = None
        self.peer_enabled = True
        self.stopping = False
        self.thread = threading.Thread(
            target=self.loop, daemon=True, name="box-sampler"
        )
        self.thread.start()

    def set_policy(self,prefs):
        if self.adaptive:
            self.adaptive.set_policy(prefs.get("sampling","balanced"),prefs.get("maximum",self.adaptive.device.maximum))

    def hardware(self):
        a=self.adaptive
        return dict(maximum=self.workers,limit=a.policy[1] if a else self.workers,
            current=a.current if a and self.request else 0,
            gpu=self.gpu.status() if self.gpu else 'cpu',
            physical=a.device.physical if a else None,logical=a.device.logical if a else os.cpu_count(),
            efficient=a.device.efficient if a else None)

    def reset(self):
        self.match += 1
        self.last_spike = None
        self.cool_until = 0.0
        self.target, self.slow, self.changed = self.workers, 0, 0
        self.invalidate()

    def attach(self, path):
        from peer import Link
        self.peer = Link(self, path)

    def close(self):
        if self.peer:
            self.peer.stop.set()
        self.stopping = True
        self.reset()
        self.thread.join(5)

    def latency(self, seconds, recognition_cpu=0.0):
        now = time.monotonic()
        # Discount verified recognition CPU only for isolated menu spikes.
        # CPU preemption, queue delays, consecutive stalls and final bids
        # retain the original wall-clock protections.
        spike = seconds if self.bidding else seconds - min(.12, recognition_cpu)
        if (self.plan or self.adaptive) and spike > (0.115 if self.bidding else 0.140):
            if self.last_spike and now - self.last_spike < 2.0:
                self.cool_until = now + 1.0
                if hasattr(self,"boost"):self.boost.value = 0
            self.last_spike = now
        # Never halve the entire pool for a single OCR cold start.
        # A normal 4K capture can take 75-100 ms even at idle. Keep
        # adaptive bid throttling aligned with the sustained stall guard.
        adaptive_bid = self.bidding and self.adaptive
        slow_limit = .115 if adaptive_bid else (.075 if self.bidding else .18)
        self.slow = self.slow + 1 if seconds > slow_limit else 0
        if now - self.changed < (0.4 if self.bidding else 0.7):
            return
        if self.slow >= 2:
            if self.plan or self.adaptive:
                self.cool_until = now + 2
                self.target = min(self.target, 8)
            self.target = max(1, self.target // 2)
            self.slow = 0
        elif seconds < (.105 if adaptive_bid else (.035 if self.bidding else .08)):
            self.target = min(self.workers, self.target + 2)
        else:
            return
        self.changed = now

    def contribute(self, key, part):
        # The menu worker uses independent seeds. Admit only compatible measures.
        request = self.request
        if request and request[0][2] == key:
            self.extra.append((request[3][0], part))

    def first(self, reader, evidence):
        # Reuse the existing worker pool. First supported exact solve wins.
        self.request_work(reader, evidence, None, "first")
        result = self.latest
        if result and result[0] == self.epoch.value:
            return result[1]

    def recover(self, reader, evidence):
        if not self.safe(reader):
            return
        self.request_work(reader, evidence, None, "recover")
        result = self.latest
        if result and result[0] == self.epoch.value:
            return result[1]

    def safe(self, reader):
        return (
            reader.room
            and not reader.issue
            and not reader.grid_disputed
            and (not reader.audit.get("picker_open") or (
                reader.phase=="bid" and reader.audit.get("confirmed_bid_overlay")))
            and (reader.phase in ("pub", "gift", "lot", "buy", "bid")
                 or (reader.phase == "idle" and reader.audit.get("transition")))
            and not any(
                reader.audit.get(k)
                for k in (
                    "unstable_grid",
                    "unverified_rare",
                    "deferred_marks",
                    "verified_subset",
                )
            )
        )

    def poll(self, reader, evidence, post):
        if post and post.get("solver") == "integer-groups":
            # Deterministic witnesses cannot contribute independent sampling batches.
            if self.request is not None:
                self.invalidate()
            return
        if not supported(post) or post.get("cellPrice") or not self.safe(reader):
            return
        menu = reader.refiner.menu if reader.phase in ("buy", "lot") else None
        offers=reader.audit.get("offers",())
        if menu:
            from decision.menu import offer_rows, quote_ids
            rows = offer_rows(offers)
            if quote_ids(reader.phase, rows, reader.tiles) == menu[1]:
                self.fees = (menu, tuple(fee for k, fee, _ in rows if k in menu[1]))
        self.request_work(reader, evidence, signature(post), menu)
        result = self.latest
        if result and result[0] == self.epoch.value:
            return result[1]

    def request_work(self, reader, evidence, sig, menu):
        self.bidding = reader.phase == "bid"
        self.transition = bool(reader.audit.get("transition"))
        self.boost.value = int(bool(self.fast and (self.transition or reader.phase == "buy")
                                    and not self.bidding and time.monotonic() >= self.cool_until
                                    and not self.slow and self.target >= 8 and not self.plan[2].value
                                    and time.monotonic() >= self.control.cool_until))
        self.bounds = getattr(getattr(reader, "price_axis", None), "bounds", None)
        key = (self.match, reader.venue, evidence.key)
        # A pending menu first pass may still be running at the bid transition.
        integer_bid = (menu == "first" and self.bidding and reader.venue == WEALTHY.name
                       and len(getattr(evidence, "facts", ())) >= 8)
        if integer_bid:
            key += ("integer-bid",)
        # A refinement changing only the algorithm used for a complete
        # category is not a new observation. Keep both existing pools.
        if sig and sig[2] and self.request and self.request[0]==key:
            prev=self.request[1]
            # Replicated empirical and unweighted draws already have
            # separate pools. A single refinement toggling E/ must not
            # discard them when both routes admit exactly the same draws.
            if (prev and str(prev[0]).removeprefix("E/")==str(sig[0]).removeprefix("E/")
                    and prev[1:3]==sig[1:3] and prev[4:]==sig[4:]
                    and (prev[3]==sig[3] or {prev[3],sig[3]}=={False,True})):
                sig=prev
        self.last = time.monotonic()
        if self.request is None or self.request[:3] != (key, sig, menu):
            bank = copy(reader.bank)
            bank.stream_signature = sig
            bank.integer_bid = integer_bid
            bank.__dict__.pop("proposal_cache", None)
            bank.__dict__.pop("_prices", None)
            carry = None
            previous = self.latest
            if (
                sig
                and previous
                and previous[0] == self.epoch.value
                and self.request
                and self.request[:2] == (key, sig)
            ):
                # Same evidence across offer/auction transitions. Drop the
                # obsolete menu, keep the last cumulative price distribution.
                carry = previous[1].copy()
                carry.pop("_purchase", None)
                if "progress" in carry:
                    carry["progress"] = carry["progress"].copy()
                    carry["progress"].pop("resumedQuotes", None)
            if not (sig and self.request and self.request[:2] == (key, sig)):
                self.floor.value = self.epoch.value + 1
            self.epoch.value += 1
            publish_menu(self.live_menu, self.epoch.value, menu if sig else None)
            self.latest = (self.epoch.value, carry) if carry else None
            self.request = (
                key,
                sig,
                menu,
                (
                    self.epoch.value,
                    evidence,
                    bank,
                    reader.room_values,
                    reader.opponents,
                    menu,
                ),
            )
            self.wake.set()
        if self.stats and self.stats[0] == self.epoch.value:
            reader.audit["sampling"] = dict(self.stats[1], weightGpu=self.hardware()["gpu"])
        if self.error:
            reader.audit["stream_error"] = self.error

    def invalidate(self):
        self.boost.value = 0
        self.floor.value = self.epoch.value + 1
        self.epoch.value += 1
        self.request = self.latest = None
        self.wake.set()

    def loop(self):
        if self.adaptive and os.name=="nt" and os.getenv("AUCTION_GRID_RUNTIME","").lower()!="cpu" and os.getenv("AUCTION_WEIGHT_GPU","1")!="0":
            try:
                from valuation.accelerator import Service, driver_present
                if driver_present():
                    self.gpu=Service(self.ctx,self.workers)
            except (OSError,RuntimeError,MemoryError,ValueError,ImportError):
                self.gpu=None
        pool = ProcessPoolExecutor(
            self.workers,
            mp_context=self.ctx,
            initializer=init_worker,
            initargs=(self.epoch,self.plan,self.floor,self.boost,self.fast,self.gpu.shared if self.gpu else None,self.live_menu),
        )
        # On Windows the first submit pays for spawning and importing the
        # worker. On larger machines prepare the three initial menu jobs
        # and a price-only slot, without submitting any speculative solve.
        if os.name == "nt" and self.adaptive and not self.request and not self.stopping:
            from adaptive import memory
            mode, manual = self.adaptive.policy
            free = memory()[1]
            if free >= 3072:
                warm = 4 if free >= 6144 and self.workers >= 8 and mode != "smooth" else 2
                for _ in range(min(warm, self.workers, manual if mode == "custom" else self.workers)):
                    pool.submit(os.getpid)
        pending = {}
        current = mix = None
        prior = route = None
        retired = 0
        def peer_stats():
            if not self.peer:return {}
            return dict(self.peer.status(),merged=sum(remote.values()),
                        selected=remote[routes.selected],quotes=remote_quotes)
        def target_depth():
            # Prequeue only behind a healthy, fully occupied local pool.
            # Never borrow a local slot for network I/O or expand bid concurrency.
            if (not self.adaptive and capacity==self.workers and not bid and mode in ("probe","steady")
                and self.peer and self.peer_enabled and remote.total() and self.target>=capacity):
                return capacity+2
            return capacity
        def submit(work, seed, budget, *, verified=False):
            nonlocal pair_count, split_count
            if sig and menu and capacity > 1:
                if (not pair and not pair_count and capacity>=4
                        and menu[-1] in ("buy", "lot") and len(menu[1])>1):
                    # Start independent full comparisons on the first free
                    # workers. Keep the same three price-only jobs per six.
                    pair.extend((menu,menu,menu,None,None,None))
                    pair_count=3
                if not pair:
                    # Measure the current evidence only. Keep alternating
                    # price-only slots so menu draws cannot block the HUD.
                    slow = (elapsed > .9 * max(1, completed_count)
                            or (not completed_count and time.monotonic()-started > .9))
                    split = slow and len(menu[1]) > 1 and pair_count % 2 == 0
                    split_count += int(split)
                    pair.extend(menu_pair(menu, priority if pair_count % 2 == 0 else None, split))
                    pair_count += 1
                work = work[:-1] + (pair.popleft(),)
            # Do not change the fixed opening probe or peer-verification seeds.
            if seed != 259831 and not verified and routes.rejection_streak >= 4:
                budget = recovery.choose(budget, routes.rejection_streak)
                # A job carries its own immutable choice. Never switch modes
                # under queued work, peer checks or an unrelated next card.
                retry_bank = copy(work[2])
                retry_bank.retry_memberships = True
                work = (*work[:2], retry_bank, *work[3:])
            future = pool.submit(timed_sample, work, seed, budget)
            pending[future] = budget, time.perf_counter(), generation
            return future
        try:
            while not self.stopping:
                req = self.request
                if req is None or time.monotonic() - self.last > 3:
                    self.wake.wait(0.3)
                    self.wake.clear()
                    continue
                key, sig, menu, job = req
                generation, evidence, bank, _, model, _ = job
                if current is not req:
                    keep = bool(sig and current and current[:2] == req[:2]
                                and current[3][0] >= self.floor.value)
                    if current and current[0][0] != key[0]:
                        retired = 0
                    elif current and not keep:
                        retired += len(pending)
                    if not keep:
                        for f in pending:
                            f.cancel()
                        pending.clear()
                    old = current
                    # A mean first-pass request has no pricing signature yet.
                    # Retain the previous pool for a nested count preview until
                    # this exact observation has a supported signature.
                    if sig is None and old and old[1] and old[0][:2] == key[:2]:
                        prior = (old, mix if route is None or route[1:3] == old[1][1:3] else None)
                    elif sig and prior and old and old[1] is None:
                        old, mix = prior
                        route = None
                    if sig or (prior and prior[0][0][:2] != key[:2]):
                        prior = None
                    current = req
                    if not keep or old[3][2].room != bank.room:
                        if (
                            old
                            and sig
                            and old[1]
                            and old[0][:2] == key[:2]
                            and old[1][1:8] == sig[1:8]
                            and (route is None or route[1:3] == sig[1:3])
                            and mix
                        ):
                            preview = mix.filter_counts(old[3][1], evidence)
                            if preview and generation == self.epoch.value:
                                preview["progress"] = dict(
                                    batches=0, stable=False, reused=True
                                )
                                PriceAxis.prepare(preview, self.bounds)
                                self.latest = generation, preview
                        mix = Mixture(bank.room, model)
                        route = None
                        routes = Routes(sig, bank.room, model, evidence.reveal.categories)
                    routes.reset_menu(menu)
                    # Republish without waiting for another solve. Only a
                    # matching cumulative snapshot can carry a recommendation.
                    latest = self.latest
                    if (keep and route in routes.resumed and latest
                            and latest[0] == generation and latest[1].get("progress")):
                        carried = latest[1].copy()
                        prices = publish_quotes(carried, menu, routes.quotes[route])
                        if prices and self.request is req and self.epoch.value == generation:
                            carried["progress"] = dict(carried["progress"],
                                resumedQuotes=routes.resumed[route])
                            self.latest = generation, carried
                    remote = Counter()
                    remote_quotes = 0
                    last_stats = 0
                    priority = None
                    published = failures = 0
                    priced_cards = set()
                    pair = deque()
                    pair_count = split_count = completed_count = 0
                    costs = Counter()
                    merged_cpu = Counter()
                    elapsed = 0.0
                    started = time.monotonic()

                    first = menu == "first"
                    peer_done = peer_hits = 0
                    replay = deque(maxlen=10)
                    checking = set()
                    base_size = stream_budget(evidence, bank.room)
                    recovery = BatchRecovery(base_size)
                    size = base_size if sig or first else max(3584, base_size)
                if sig is None and self.latest and self.latest[0] == generation:
                    self.wake.wait(0.1)
                    self.wake.clear()
                    continue
                bid = self.bidding
                capacity = (
                    min(self.target, 4 if bid else 8)
                    if self.plan
                    else (min(self.target, 4) if bid else self.target)
                )
                mode = "fallback" if self.plan else "baseline"
                if (
                    self.plan and not self.adaptive
                    and not self.plan[2].value
                    and time.monotonic() >= self.next_check
                ):
                    from worker_schedule import available

                    self.next_check = time.monotonic() + 3.0
                    if not available():
                        self.plan[2].value = 1
                if self.adaptive:
                    now=time.monotonic()
                    if self.gpu and now<self.cool_until:
                        self.gpu.pause.value=max(self.gpu.pause.value,self.cool_until)
                    capacity=self.adaptive.budget(generation,bid,routes.selected,
                        routes.accepted[routes.selected]-remote[routes.selected],
                        merged_cpu["gain",routes.selected],now,self.target,now<self.cool_until)
                    mode=self.adaptive.phase
                elif self.plan and not self.plan[2].value:
                    now = time.monotonic()
                    if self.schedule == "split":
                        capacity = min(self.target, 8 if bid else 16)
                        mode = "split"
                    else:
                        capacity = self.control.budget(
                            generation,
                            bid,
                            routes.selected,
                            routes.accepted[routes.selected] - remote[routes.selected],
                            now,
                            self.target,
                            now < self.cool_until,
                        )
                        mode = self.control.phase
                if menu == "first" and self.peer and self.peer_enabled:
                    for seed, hit in self.peer.drain(generation):
                        peer_done += 1
                        if hit:
                            peer_hits += 1
                            replay.append(seed)
                depth = target_depth() if sig else capacity if menu == "first" else min(capacity, 3)
                if menu == "first" and not completed_count:
                    depth = opening_depth(evidence, depth, time.monotonic()-started)
                while (
                    len(pending) < depth
                    and generation == self.epoch.value
                ):
                    if first:
                        submit(job, 259831, opening_budget(evidence, bank.room))
                        first = False
                        continue
                    if replay:
                        seed = replay.popleft()
                        checking.add(submit(job, seed, first_budget(evidence, bank.room, seed), verified=True))
                        continue
                    seed = next(SEEDS)
                    submit(job, seed, size)
                if not pending:
                    self.wake.wait(0.02)
                    continue
                ready, _ = wait(pending, timeout=0.08, return_when=FIRST_COMPLETED)
                # A menu may have changed during wait(). Let the next iteration
                # inspect the previous futures before consuming their results.
                if self.request is not req:
                    continue
                completed = []
                while self.extra:
                    stamp, part = self.extra.popleft()
                    if stamp == generation and sig:
                        completed.append(((part, {}), SIZE, None))
                for f in ready:
                    verified_peer = f in checking
                    checking.discard(f)
                    budget, sent, source = pending.pop(f)
                    elapsed += time.perf_counter() - sent
                    completed_count += 1
                    try:
                        result, timing = f.result()
                        quoted = timing.pop("quoteGeneration", None)
                        costs.update(timing)
                        costs["queueAndTransfer"] += max(0, time.perf_counter()-sent-timing["worker"])
                        if result and source != generation:
                            if quoted != generation:
                                result = (result[0], {})
                            elif result[1]:
                                costs["carriedQuotes"] += 1
                            costs["carriedJobs"] += 1
                    except Exception as exc:
                        routes.reject("worker_"+type(exc).__name__)
                        self.error = type(exc).__name__
                        continue
                    if generation != self.epoch.value:
                        continue
                    if result and sig is None:
                        if menu == "first":
                            result["firstSource"] = "mac-verified" if verified_peer else "windows"
                        self.latest = generation, result
                        break
                    if not result:
                        routes.reject("insufficient_support" if timing.get("lowSupport") else "no_supported_result")
                        failures += 1
                        if failures >= min(self.workers,8) and not mix.count:
                            size = max(size, 3584)
                        continue
                    completed.append((result, budget, timing["cpu"]))
                # Always refill local work first. A peer never owns a Windows
                # slot, the local probe counter or the recovery budget.
                if sig and self.request is req:
                    while len(pending) < target_depth() and generation == self.epoch.value:
                        submit(job, next(SEEDS), size)
                local_end = len(completed)
                if sig and self.peer and self.peer_enabled:
                    completed.extend((v, base_size, None) for v in self.peer.drain(generation))
                for idx, (result, budget, cpu) in enumerate(completed):
                    external = idx >= local_end
                    part, batch = result
                    merge_start = time.perf_counter()
                    existing = routes.pools.get(part[0])
                    before = existing.effective()[0] if existing and existing.count else 0.
                    accepted = routes.add(part,batch,budget)
                    costs["merge"] += time.perf_counter() - merge_start
                    if not accepted:
                        if external:continue
                        failures+=1
                        if failures>=min(self.workers,8) and not mix.count:
                            size=max(size, 3584)
                        continue
                    if external:
                        remote[part[0]] += 1
                        remote_quotes += bool(batch)
                    if cpu is not None:
                        merged_cpu[part[0]] += cpu
                        pool_now = routes.pools[part[0]]
                        merged_cpu["gain",part[0]] += pool_now.effective()[0] - before
                    if routes.selected is None or part[0]!=routes.selected:
                        continue
                    if route!=routes.selected:
                        priority=None
                        priced_cards.clear()
                        published=0
                    route=routes.selected
                    mix=routes.pools[route]
                    quotes=routes.quotes.get(route,[])
                    now = time.monotonic()
                    # A stable box can still be waiting for its first usable
                    # card comparisons. Bypass display throttling once per card.
                    card_ready = (menu and batch and any(k not in priced_cards and
                             sum(k in q for q in quotes) >= 3 for k in batch))
                    interval = .45 if self.transition else 1.4 if mix.streak >= 3 else .55
                    if mix.count < 2 or (not card_ready and now - published < interval):
                        continue
                    if requires_pool_gate(route) and np.any(mix.effective() < (32,12)):
                        continue
                    # Refill freed slots before distribution and policy work.
                    if generation == self.epoch.value and self.request is req:
                        while len(pending) < target_depth():
                            seed = next(SEEDS)
                            submit(job, seed, size)
                    box = mix.snapshot(evidence)
                    if alternate_price_route(route, sig):
                        box["layoutApproximation"] = not route[1]
                    if route[-1]:
                        box["streamPrior"] = len(job[3])
                    PriceAxis.prepare(box, self.bounds)
                    if route[2]:
                        box["completeCategories"] = route[2]
                    box["progress"]["categoryWeighted"] = route[3]
                    if route in routes.resumed:
                        box["progress"]["resumedQuotes"] = routes.resumed[route]
                    prices = publish_quotes(box, menu, quotes)
                    if prices:
                        priced_cards.update(prices)
                    if prices and self.fees and menu == self.fees[0]:
                        from refine import priority_card
                        priority = priority_card(menu, prices, self.fees[1])

                    costs["publish"] += time.monotonic()-now
                    if generation == self.epoch.value:
                        self.error = None
                        self.stats = (
                            generation,
                            dict(
                                epoch=generation,
                                workers=capacity,
                                schedule=mode,
                                profile=self.schedule,
                                peer=peer_stats(),costs=cost_report(costs, merged_cpu, routes, len(pending)),
                                completed=completed_count,batchBudget=size,recoveryBudgets=dict(recovery.budgets),
                                priorityCard=priority,splitPairs=split_count,
                                retired=retired,
                                **rates(costs,merged_cpu,routes,now-started), **routes.report(),
                                meanJobMs=round(
                                    1000 * elapsed / max(1, completed_count)
                                ),
                                elapsedMs=round(1000 * (now - started)),
                                publishMs=round(1000 * (time.monotonic() - now)),
                                ess=box["ess"],
                                layouts=box["layouts"],
                            ),
                        )
                        self.latest = generation, box
                        published = last_stats = now
                now=time.monotonic()
                if menu == "first" and generation == self.epoch.value and (
                        now-last_stats >= .5 or (self.latest and self.latest[0] == generation)):
                    self.stats = generation, dict(epoch=generation, stage="first", workers=capacity,
                        schedule=mode, profile=self.schedule, completed=completed_count,
                        peer=dict(peer_stats(), completed=peer_done, supported=peer_hits),
                        elapsedMs=round(1000*(now-started)), batchBudget=size,recoveryBudgets=dict(recovery.budgets),
                        inFlight=len(pending), rejected=failures,
                        costs=cost_report(costs,merged_cpu,routes,len(pending)),
                        meanJobMs=round(1000*elapsed/completed_count) if completed_count else None,
                        **rates(costs,merged_cpu,routes,now-started))
                    last_stats = now
                if sig and generation==self.epoch.value and now-last_stats>=1:
                    # Even an epoch with no publication must be observable.
                    self.stats=generation,dict(epoch=generation,workers=capacity,schedule=mode,profile=self.schedule,
                        peer=peer_stats(),costs=cost_report(costs, merged_cpu, routes, len(pending)),
                        completed=completed_count,batchBudget=size,recoveryBudgets=dict(recovery.budgets),retired=retired,priorityCard=priority,splitPairs=split_count,
                        elapsedMs=round(1000*(now-started)),
                        meanJobMs=round(1000*elapsed/max(1,completed_count)),
                        **rates(costs,merged_cpu,routes,now-started), **routes.report())
                    last_stats=now
        except Exception as exc:
            self.error = type(exc).__name__
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            if self.gpu:self.gpu.close()
