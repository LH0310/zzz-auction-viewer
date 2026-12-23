"""Recheck confirmed outlines after a visible reveal. Log scores, never pixels."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os

import cv2 as cv
import numpy as np
from game_rules import CARDS, ITEMS


def picture_count(k):
    card = CARDS.get(k)
    # 5004 counts categories, not pictures. It has no fixed item count.
    return card["args"][1] if card and card["args"][0] == 4 and card["f"] in (2,14,15,16) else 0


def outline_marks(base, tiles, expected):
    from item_fingerprint import locate
    before = {locate(t) for t in base if t.get("w") and t.get("q") and not t.get("region")}
    fresh = [{f:t[f] for f in ("x","y","w","h","q")} for t in tiles
             if t.get("w") and t.get("h") and t.get("q") and not t.get("region")
             and not t.get("dashed") and locate(t) not in before]
    return fresh if len(fresh) <= expected else []


def largest_targets(tiles):
    # An existing outline may just have turned face up. Probe all equal
    # maxima, without claiming that any one of them was the revealed item.
    solid = [t for t in tiles if t.get("w") and t.get("h") and not t.get("region")
             and not t.get("dashed")]
    area = max((t["w"]*t["h"] for t in solid), default=0)
    return [t for t in solid if t["w"]*t["h"]==area and t.get("q") in ("S","Z")
            and "itemId" not in t]


def picture_detail(marks, expected, identified):
    from item_fingerprint import locate
    known = {(locate(t), t.get("q")) for t in identified or ()}
    named = sum((locate(t), t["q"]) in known for t in marks)
    return f"轮廓 {len(marks)}/{expected} · 物品 {named}/{expected}"


def pose_search(tile, t, report):
    """Allow scale and position drift, keeping both encoders on the SAME crop."""
    from item_fingerprint import catalog_bank, catalog_features, catalog_peers
    grade = t["q"]
    if grade not in ("S", "Z") or np.ptp(tile, axis=(0,1)).max() < 80:
        return
    h,w = tile.shape[:2]
    side = min(h,w)
    chips = []
    for ratio in (.64,.70,.76,.81,.86,.92,.98):
        size = round(side*ratio)
        for dx in (-.04,0,.04):
            for dy in (-.04,0,.04):
                center = (w/2-.5+side*dx,h/2-.5+side*dy)
                chips.append(cv.resize(cv.getRectSubPix(tile,(size,size),center),
                                       (16,16),interpolation=cv.INTER_AREA))
    ids, first, second = catalog_bank(grade)
    a,b = catalog_features(chips)
    sim = np.minimum(a @ first.T,b @ second.T).max(0)
    i = int(sim.argmax())
    j = int(ids[i])
    gap = float(sim[i]-sim[ids!=j].max())
    peer = float(sim[i]-sim[catalog_peers(grade)[j]].max(initial=0))
    s = float(sim[i])
    report.update(candidate=j, score=round(s,4), gap=round(gap,4), peer=round(peer,4))
    q,c,u,v,_ = ITEMS[j]
    if (q,u,v)!=(grade,t["w"],t["h"]) or t.get("c") not in (None,c):
        report["reason"]="geometry"
        return
    if s>=.86 and gap>=.10 or s>=.92 and gap>=.03 and peer>=.045:
        return j,round(s,4),round(gap,4)
    report["reason"]="ambiguous"


def paired_pose(tile, t, j, scores):
    """Break a close global tie only when the rival has a different footprint.

    Require two global projection winners and the same independently cropped
    catalogue pose. The live reviewer still requires three matching frames.
    """
    from item_fingerprint import catalog_score
    grade, category, w, h, _ = ITEMS[j]
    if (grade != "S" or w*h != 2 or (grade,w,h) != (t["q"],t["w"],t["h"])
            or t.get("c") not in (None, category)):
        return
    peers = [i for i,row in enumerate(ITEMS) if i != j and row[0] == grade
             and tuple(row[2:4]) == (w,h)]
    for row in scores:
        if row.argmax() != j or row[j] < .84 or row[j]-row[peers].max(initial=0) < .06:
            return
    leader, score, gap, peer = catalog_score(tile, grade)
    if leader == j and score >= .86 and gap >= .005 and peer >= .11:
        return j, round(score,4), round(gap,4)


def inspect_pictures(grid, targets, cache, diagnostics=None):
    from recognition.overlays import rim_ok
    from item_fingerprint import (locate, similarities, best_score, accept_score,
                                  confirm_picture, detailed_icon, live_pose, match_framed)
    hsv = cv.cvtColor(grid, cv.COLOR_BGR2HSV)
    found = {}
    for t in targets:
        x,y,w,h = k = locate(t)
        report = dict(box=k, grade=t['q'])
        if diagnostics is not None:
            diagnostics.append(report)
        if not rim_ok(hsv,t,True,True,True,picture=True):
            report["reason"]="rim"
            continue
        tile = grid[y*30:(y+h)*30,x*30:(x+w)*30]
        small = min(w,h)==1
        cx,cy = x*30+w*15,y*30+h*15
        radius = 21 if small else max(w,h)*15+10
        pixels = grid[max(0,cy-radius):cy+radius,max(0,cx-radius):cx+radius]
        token = (k,t['q'],t.get('c'),pixels.tobytes())
        if token in cache:
            result,detail = cache[token]
            report.update(detail)
        else:
            report["reason"]="no_match"
            if small:
                result = detailed_icon(grid,t)
            else:
                im = cv.copyMakeBorder(grid,105,75,118,374,cv.BORDER_CONSTANT)
                scores = similarities(im,t)
                result = (accept_score(t,best_score(scores)) or match_framed(scores,t)
                          or confirm_picture(im,t,scores,received=True) or live_pose(im,t)
                          or pose_search(tile,t,report))
            if result:
                report.update(reason="hit",item=int(result[0]))
            if len(cache)>=48:
                cache.clear()
            cache[token] = result,dict(report)
        if result:
            found[k] = result
    return found


def displayed_pictures(tiles, identity, offers, phase, confirmed, audit, *, largest_skill=False):
    """A flipped public card can have unreadable text. Never invent a receipt."""
    from item_fingerprint import locate
    unknown = phase == "pub" and any(o.get("given") and not o.get("id")
                                    and o.get("source", phase) == phase for o in offers)
    if not (unknown or confirmed):
        # Vivian can turn over a largest item without a card receipt.
        # Do not infer its identity from the skill or select between ties.
        if not largest_skill:
            return []
        tiles = largest_targets(tiles)
    # Require independent agreement between the live artwork component and
    # the stable board. A previously known outline can also turn face up.
    boxes = {(locate(t),t.get("q")) for t in identity.boxes}
    visible = [t for t in tiles if t.get("q") and t.get("w") and t.get("h")
               and not t.get("dashed") and not t.get("region")
               and (locate(t),t["q"]) in boxes and locate(t) not in identity.disputed]
    if visible:
        audit["visible_pictures"] = dict(candidates=len(visible),unread=unknown,
            locked=sum(locate(t) in identity.locked for t in visible))
    return [t for t in visible if locate(t) not in identity.locked]


# Keep the capture loop nonblocking. Use at most one additional thread for
# a multi-item reveal. Each lane owns its cache, even when a task raises.
_assist = ThreadPoolExecutor(1, thread_name_prefix="picture-assist")


def review_batch(grid, targets, cache, extra_cache, diagnostics):
    if len(targets) < 3 or (os.cpu_count() or 1) < 4:
        return inspect_pictures(grid, targets, cache, diagnostics)
    split = (len(targets) + 1) // 2
    tail = []
    future = _assist.submit(inspect_pictures, grid, targets[split:], extra_cache, tail)
    try:
        hits = inspect_pictures(grid, targets[:split], cache, diagnostics)
    finally:
        more = future.result()
    diagnostics.extend(tail)
    hits.update(more)
    return hits


class PictureReview:
    """Follow verified reveal locations briefly across menu boundaries."""
    def __init__(self):
        self.diagnostics = []
        self.frames = deque(maxlen=5)
        self.early = deque(maxlen=3)
        self.cache = {}
        self.extra_cache = {}
        self.future = None
        self.votes = {}
        self.targets = {}
        self.until = self.last = -1
        self.receipt = None

    def capture(self,receipt,grid,now):
        # Keep early frames until the card and its geometry are confirmed.
        if receipt!=self.receipt and (not self.early or now-self.early[-1][1]>=.075):
            self.early.append((receipt,now,grid.copy()))

    def observe(self, identity, grid, now, tiles, receipt, marks, audit):
        from item_fingerprint import locate, picture_worker
        current = {locate(t):t for t in tiles if t.get('w') and t.get('h')
                   and not t.get('region') and not t.get('dashed')}
        if self.future and self.future.done():
            try:
                results = self.future.result()
            except Exception as exc:
                audit['picture_error'] = type(exc).__name__
                results = {}
            self.future = None
            if self.diagnostics:
                audit["picture_checks"] = self.diagnostics
            for k,hit in results.items():
                if k not in current or k in identity.disputed:
                    continue
                j = hit[0]
                t = current[k]
                if t.get('q') != ITEMS[j][0] or t.get('c') not in (None,ITEMS[j][1]):
                    continue
                old,n = self.votes.get(k,(None,0))
                n = n+1 if old==j else 1
                self.votes[k] = j,n
                if n >= 3:
                    if k in identity.locked and identity.locked[k][0]!=j:
                        identity.disputed.add(k)
                        del identity.locked[k]
                    else:
                        identity.locked[k] = hit
                        audit.setdefault('picture_confirmed',[]).append(j)
        if receipt and marks:
            if self.receipt != receipt:
                self.receipt = receipt
                self.until = now+12
            for t in marks:
                self.targets[locate(t)] = t['q']
        if now > self.until:
            self.frames.clear()
            self.targets.clear()
            return
        targets = [dict(current[k]) for k,q in self.targets.items()
                   if k in current and current[k].get('q')==q
                   and k not in identity.locked and k not in identity.disputed]
        if not targets:
            self.frames.clear()
            return
        if marks and self.early:
            for key,stamp,pic in self.early:
                if key==receipt and 0<=now-stamp<=1.5 and stamp>self.last:
                    self.frames.append((pic,targets))
                    self.last=stamp
            self.early.clear()
        if now-self.last >= .075:
            self.last = now
            self.frames.append((grid.copy(),targets))
        while not self.future and self.frames:
            # Earlier frames can still contain an expensive search for
            # artwork that has since reached the three-vote threshold.
            pic,queued = self.frames.popleft()
            queued = [t for t in queued if locate(t) not in identity.locked
                      and locate(t) not in identity.disputed]
            if queued:
                self.diagnostics = []
                self.future = picture_worker().submit(
                    review_batch,pic,queued,self.cache,self.extra_cache,self.diagnostics)
