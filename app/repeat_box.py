"""Anonymous Wealthy settlement index. No historical evidence enters the sampler."""
import json
from pathlib import Path
from itertools import product
from math import prod
from collections import Counter, defaultdict

import numpy as np

from game_rules import ITEMS, WEALTHY
from grid_geometry import rect
from valuation.bank import Bank
from valuation.constraints import Plan
from valuation.posterior import distribution, quantiles

SEED = "wealthy-boxes.json"
INVALID = (KeyError, TypeError, ValueError, IndexError, OverflowError, AttributeError)


def compact(rows):
    return [(r["x"], r["y"], r["w"], r["h"], r["id"] if "id" in r else r["options"]) for r in rows]


class Index:
    def __init__(self):
        self.boxes = []
        self.by_value = defaultdict(list)
        self.votes = defaultdict(list)

    def add(self, value, rows):
        mask = total = 0
        positions = {}
        for x, y, w, h, i in rows:
            ids = (i,) if type(i) is int else tuple(i)
            if not ids or any(type(k) is not int or not 0 <= k < len(ITEMS) for k in ids):
                return False
            i = ids[0]
            if any(ITEMS[k][0] != ITEMS[i][0] or ITEMS[k][2:] != ITEMS[i][2:] for k in ids):
                return False
            q, c, width, height, price = ITEMS[i]
            bits = rect(x, y, w, h)
            if mask & bits or (w, h) != (width, height):
                return False
            mask |= bits
            total += price
            positions[x, y, w, h] = ids
        if total != value or len(positions) < 8:
            return False
        for j in self.by_value[value]:
            old = self.boxes[j][1].keys()
            if len(old & positions.keys()) >= .7 * len(old | positions.keys()):
                return False
        j = len(self.boxes)
        self.boxes.append((value, positions))
        self.by_value[value].append(j)
        for shape, ids in positions.items():
            q = ITEMS[ids[0]][0]
            self.votes[shape, q, None].append(j)
            for c in {ITEMS[i][1] for i in ids}:
                self.votes[shape, q, c].append(j)
        return True

    def learn(self, game, review):
        if (game.get("venue") != WEALTHY.name or review.get("status") != "accepted"
                or review.get("conflicts") or not game["stock"].get("verified")):
            return
        from stock import amount
        try:
            self.add(amount(game), compact(game["stock"]["items"]))
        except INVALID:
            # A verified sum may still have unresolved same-price identities.
            return

    def match(self, tiles, facts):
        observed = {}
        votes = Counter()
        for t in tiles:
            if t.get("region") or t.get("dashed") or not (t.get("w") and t.get("h") and t.get("q")):
                continue
            shape = t["x"], t["y"], t["w"], t["h"]
            if shape in observed:
                return
            observed[shape] = t
            votes.update(self.votes.get((shape, t["q"], t.get("c") or None), ()))
        n = len(observed)
        if n < 8 or not votes:
            return
        top = votes.most_common(2)
        j, score = top[0]
        gap = score - (top[1][1] if len(top) > 1 else 0)
        if score < max(8, .85*n) or gap < 3 or n-score > max(1, n//10):
            return
        value, positions = self.boxes[j]
        choices = positions.copy()
        for t in tiles:
            if t.get("region") or t.get("dashed"):
                continue
            shape = t["x"], t["y"], t.get("w"), t.get("h")
            if shape not in positions:
                if t.get("itemId") is not None:
                    return
                continue
            choices[shape] = [i for i in positions[shape]
                              if (t.get("itemId") is None or t["itemId"] == i)
                              and (not t.get("c") or t["c"] == ITEMS[i][1])
                              and (not t.get("q") or t["q"] == ITEMS[i][0])]
            if not choices[shape]:
                return
        if facts:
            if prod(map(len, choices.values())) > 256:
                return
            bank = Bank(np.array(list(product(*choices.values()))), room=WEALTHY.name)
            if not Plan({int(k): v for k, v in facts.items()}).likelihood(bank, final=True).any():
                return
        return dict(value=value, score=score, visible=n, gap=gap, size=len(self.boxes))


def load(before):
    path = Path(__file__).with_name(SEED)
    try:
        data = json.loads(path.read_bytes())
        if data["venue"] != WEALTHY.name or not data["before"] <= before:
            return Index()
        index = Index()
        for value, rows in data["boxes"]:
            index.add(value, rows)
        return index
    except (OSError, *INVALID):
        return Index()


def add_local(index, folder, before):
    """Append optional local matches after the bundled and personal history."""
    import hashlib
    path = Path(folder) / "wealthy-r14-extra.json"
    try:
        if path.is_symlink() or path.stat().st_size > 1024 * 1024:
            return 0
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != "2fe3304cf3810d03d500220c7cd166dca68d985fe616a2d3baab16c18fa533b6":
            return 0
        data = json.loads(raw)
        if data["venue"] != WEALTHY.name or data["before"] > before:
            return 0
        return sum(index.add(value, rows) for value, rows in data["boxes"])
    except (OSError, *INVALID):
        return 0


def lookup(reader, info):
    index = getattr(reader, "repeat_index", None)
    if (not index or reader.rules != WEALTHY or not reader.room or reader.collection.conflict
            or reader.grid_disputed or info.get("partial") or info.get("subsetNote")
            or any(reader.audit.get(k) for k in ("unstable_grid", "verified_subset",
                                                  "deferred_marks", "unverified_rare", "picker_open",
                                                  "value_conflict", "disputed_rare", "skill_transition"))):
        return
    try:
        return index.match(reader.tiles, reader.facts)
    except INVALID:
        return None


def strong_match(hit):
    return hit["score"] == hit["visible"] >= 8 and hit["gap"] >= 5


def blend(info, hit, post):
    """Use a single historical price for strong matches. Keep pooled draws intact."""
    value = hit["value"]
    hist = info.get("hist")
    if hist and (not post or post.get("_hist") is not hist):
        return
    strong = strong_match(hit)
    if hist and not strong:
        v = np.rint(.9 * value + .1 * np.asarray(post["v"], dtype=float)).astype(np.int64)
        w = post["w"]
        weight = .9
    else:
        v, w = np.array([value]), np.ones(1)
        weight = 1.
    mixed = dict(v=v, w=w)
    hist = mixed["_hist"] = distribution(mixed)
    info.update(hist=hist, q=quantiles(v, w, (.1, .25, .5, .9)),
                repeatBox=dict(hit, weight=weight, mean=hist["mean"]))
    return mixed
