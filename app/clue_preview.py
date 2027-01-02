"""Isolated approximate menu hints. Never publish a posterior or an action."""
from copy import copy
import threading
import time

from decision.information import quote, SPARSE_QUOTE
from game_rules import CARDS, WEALTHY
from valuation.bank import Bank
from valuation.service import supported
from valuation.work import obsolete, checkpoint, Cancelled


def inventory_support(post):
    """Effective inventory count after folding permutations and layout siblings."""
    import numpy as np
    valid = post["w"] > 0
    items = np.sort(post["source"].ids[valid], axis=1)
    _, group = np.unique(items, axis=0, return_inverse=True)
    weights = np.bincount(group.ravel(), weights=post["w"][valid])
    return weights.sum()**2 / (weights @ weights) if weights.size else 0.


class PreviewBank(Bank):
    def estimate(self, tiles, facts, closed="", weights=None, *, samples=224,
                 confirmed=None, seed=259831, quality=False):
        if closed or weights is not None or quality:
            return None
        return self._estimate(tiles, facts, closed, None, samples, confirmed, seed,
                              False, groups=True)


def grouped(bank, evidence, values, opponents, seed=361182):
    # Use the ordinary evidence pipeline, including final price, tie and
    # disclosure checks. No fallback to a long second solve on this worker.
    local = object.__new__(PreviewBank)
    local.__dict__.update(vars(bank))
    local.layout = copy(bank.layout)
    local.layout.preview_rank = True
    local.proxies = {}
    local.__dict__.pop("proposal_cache", None)
    for draw, size in ((seed, 672), (seed+17239, 1344)):
        checkpoint()
        try:
            post = evidence.estimate(local, values, opponents, samples=size, seed=draw, recover=False)
        except (ValueError, ArithmeticError):
            continue
        if supported(post) and post["ess"] >= 24 and post.get("layouts", 0) >= 12:
            if size > 672 and sum(8500 <= k < 8600 for k, _ in evidence.facts) >= 7:
                if inventory_support(post) < 24:
                    continue
            return local, post
    return None


def price(bank, post, ids, phase, rd, reach, spent):
    post["_menuPhase"] = phase
    caps = []
    for k in ids:
        checkpoint()
        cap, why = quote(bank, k, post, rd, reach, spent)
        caps.append(None if why == SPARSE_QUOTE else cap)
    return caps


def eligible(evidence):
    keys = {k for k, _ in evidence.facts}
    return bool(not evidence.closed and 8002 not in keys
            and sum(8500 <= k < 8600 for k in keys) >= 2
            and not any(dict(t).get("region") or "topCell" in dict(t) for t in evidence.tiles))


def hint(view, rows, phase, fallback=None, *, owner_unknown=False):
    """Offer a reversible human preference, never a purchase or alert signal."""
    if (phase not in ("buy", "lot") or view.get("mode") not in ("read", "wait") or view.get("menuSeconds") == 0
            or view.get("freeScenarios") or view.get("slot") or view.get("lotPending")
            or view.get("lotPriority") or view.get("transition") or view.get("repeatBox")
            or view.get("subsetNote") or view.get("reveal") or view.get("informationOnly")
            or (view.get("rush") or {}).get("take") or view.get("secondPurchase")
            or (view.get("catalogueSupport") or {}).get("conflict")):
        return
    if (len(rows) != 3 or len({k for k, _, _ in rows}) != 3
            or any(g or k not in CARDS or type(f) is not int or f <= 0 for k, f, g in rows)):
        return
    cards = view.get("cards") or []
    quick = view.get("quickQuote") or {}
    caps = quick.get("caps")
    if cards:
        if len(cards) != 3 or any(c.get("dominated") or c.get("slot") != i
                                  for i, c in enumerate(cards, 1)):
            return
        caps = [c.get("budget") for c in cards]
    grouped_only = not caps or None in caps
    if grouped_only:
        if not fallback or not (view.get("refining") or view.get("partialPrices")):
            return
        caps = fallback
    if len(caps) != 3 or None in caps or any(v < 0 for v in caps):
        return
    gains = [cap - fee for cap, (_, fee, _) in zip(caps, rows)]
    best = max(gains)
    i = gains.index(best)
    # Only name a card with a large upside and a clear lead. A low first
    # sample can miss rare outcomes, so never suggest skipping early.
    fee = rows[i][1]
    second = sorted(gains)[-2]
    uncertain = best < 3*fee or best - second < 2*fee
    if phase == "lot":
        if not grouped_only:
            return  # Live auction handling already tracks price and ownership.
        label = "领拍待核 · 勿加价" if owner_unknown or view.get("lotOwnerUnknown") else "初估上限 · 等复核"
        choice = None
    elif grouped_only or uncertain:
        label = "暂估均未超买价" if best <= 0 else f"暂估最高净增 {best:+,}"
        choice = None
    else:
        label = f"暂估第{i+1}张领先"
        choice = i+1
    view["earlyClue"] = dict(label=label, slot=choice, caps=list(caps), grouped=grouped_only)


class Preview:
    def __init__(self):
        self.key = self.result = self.thread = None

    def update(self, reader, evidence, rows):
        phase, rd = reader.phase, reader.lastRound
        if (phase not in ("buy", "lot") or reader.venue != WEALTHY.name
                or not eligible(evidence) or len(rows) != 3
                or any(g or k not in CARDS for k, _, g in rows)
                or reader.spent is None or reader.grid_disputed):
            self.key = None
            return
        ids = tuple(k for k, _, _ in rows)
        reach, spent = reader.reach, reader.spent
        key = (evidence.key, ids, phase, rd, reach, spent)
        if self.key == key:
            return
        self.key = None
        if self.thread and self.thread.is_alive():
            return
        self.key = key
        bank, values, opponents = reader.bank, reader.room_values, reader.opponents
        def run():
            start = time.monotonic()
            token = obsolete.set(lambda: self.key is not key or time.monotonic()-start > 3)
            try:
                pair = grouped(bank, evidence, values, opponents)
                if pair:
                    caps = price(*pair, ids, phase, rd, reach, spent)
                    checkpoint()
                    self.result = (key, caps)
            except (ValueError, ArithmeticError, Cancelled):
                pass
            finally:
                obsolete.reset(token)
        self.thread = threading.Thread(target=run, daemon=True, name="clue-preview")
        self.thread.start()

    def current(self, reader, rows):
        if not self.result or self.result[0] is not self.key:
            return None
        if self.key == (reader.key, tuple(k for k, _, _ in rows), reader.phase,
                        reader.lastRound, reader.reach, reader.spent):
            return self.result[1]
