"""Catalogue implications when the live posterior is too sparse to quote.

No posterior, bid or learned value is returned here. A floor is conditional
on the visible facts. A feasible example is not a posterior percentile.
"""
from functools import lru_cache
from random import Random
from time import monotonic

import numpy as np

from game_rules import ITEMS, GRADES, CATS
from grid_geometry import FULL, free_mask, rect, packed_prefix
from .constraints import Plan
from .spatial import positions, choose_bit

PRICE = tuple(v//50 for *_,v in ITEMS)
AREA = tuple(w*h for _,_,w,h,_ in ITEMS)
GRADE = tuple(GRADES.index(t[0]) for t in ITEMS)
MASK = tuple(rect(0,0,w,h) for _,_,w,h,_ in ITEMS)


def pools(tiles, facts):
    high = GRADES.index(facts.get(8001, 'Z'))
    available = tuple(i for i,g in enumerate(GRADE) if g <= high and facts.get(8202+g) != 0)
    choices = []
    for t in tiles:
        if t.get("region") or not t.get("w") or t.get("dashed"):
            continue
        pool = tuple(i for i in available if t.get("itemId",i)==i
                     and ITEMS[i][2:4]==[t["w"],t["h"]]
                     and (not t.get("q") or t["q"]==ITEMS[i][0])
                     and (not t.get("c") or t["c"]==ITEMS[i][1]))
        if not pool:
            raise ValueError("已知藏品与图鉴冲突")
        choices.append((t["x"]+12*t["y"],pool))
    return available, choices


def extend(bits, prices, mask):
    result = 0
    for price in prices:
        result |= bits << price
    return result & mask


@lru_cache(512)
def minimum(scope, prices, required, upper, exact):
    # Bit i means a total of i * 50 coins is possible. At the work cap
    # stop pruning, not searching: untested counts remain admissible.
    low = len(required)
    options = [(n,scope.goal(n)) for n in range(low,upper+1) if exact in (None,n)]
    options = [(n,t) for n,t in options if t is not None]
    if not options:
        return None
    limit = min(256000,max(t for _,t in options))
    mask = (1 << (limit+1))-1
    bits = 1
    work = 0
    for forced in required:
        work += len(forced)
        if work > 650:
            return options[0]
        bits = extend(bits,forced,mask)
    count = low
    for n,target in options:
        if target > limit or work + (n-count)*len(prices)>650:
            return n,target
        while count<n:
            bits = extend(bits,prices,mask)
            work += len(prices)
            count += 1
        if bits >> target & 1:
            return n,target
    return None


def evidence_floor(tiles, facts, closed=""):
    """Sum disjoint scopes on one axis only. Never add across axes."""
    free_mask(tiles)
    available, fixed = pools(tiles,facts)
    known = [min(PRICE[i] for i in ids) for _,ids in fixed]
    floor = max(sum(known)*50, facts.get(8401,0), facts.get(8402,0))
    details = []
    by_axis = {}
    for scope in Plan(facts).scopes:
        axis,number = scope.axis,scope.number
        if axis == 1:
            from .cell_price import amounts
            table,_ = amounts(tiles,facts,closed)
            floor = max(floor,min(table.values()))
            continue
        members = {i for i in available if scope.includes(ITEMS[i])}
        required = []
        outside = set()
        for j,(_,ids) in enumerate(fixed):
            if members.issuperset(ids):
                required.append(tuple(sorted({PRICE[i] for i in ids})))
            if members.isdisjoint(ids):
                outside.add(j)
        upper = min(120//min((AREA[i] for i in members),default=1),facts.get(8201,120)-len(outside))
        count = None
        if axis == 2:
            count = facts.get(8201+number)
            if GRADES[number-1] in closed and all(t.get('w') and not t.get('region') for t in tiles):
                count = sum(t.get('q')==GRADES[number-1] for t in tiles)
        answer = minimum(scope,tuple(sorted({PRICE[i] for i in members})),tuple(required),upper,count)
        if answer is None:
            raise ValueError("均价或小计与已知藏品不相容")
        n,total = answer
        subtotal,remaining = by_axis.get(axis,(0,set(range(len(known)))))
        by_axis[axis] = subtotal+total,remaining & outside
        label = {2:dict(enumerate(GRADES,1)),3:dict(enumerate(CATS,1))}.get(axis,{}).get(number,str(number)+"格")
        details.append(dict(label=label,minimum=n,subtotal=50*total))
    for subtotal,remaining in by_axis.values():
        floor = max(floor,50*(subtotal+sum(known[j] for j in remaining)))
    return dict(floor=int(floor),groups=details)


class Group:
    """Backtrack a price equation, then place its hidden rectangles."""
    def __init__(self, scope, members, required, exact):
        self.rows = []
        self.members = members
        self.required = required
        cap = min(120//min((AREA[i] for i in members),default=1),max(12,len(required)+4))
        goals = [(n,scope.goal(n)) for n in range(len(required),cap+1) if exact in (None,n)]
        goals = [(n,t) for n,t in goals if t is not None and t<=256000]
        if not goals:
            return
        mask = (1 << (1+max(t for _,t in goals))) - 1
        prices = set(PRICE[i] for i in members)
        # Prefix of hidden items followed by the mandatory observed slots.
        self.suffix = [1]
        for _,ids in reversed(required):
            self.suffix.append(extend(self.suffix[-1],set(PRICE[i] for i in ids),mask))
        for n,t in goals:
            while len(self.suffix)<=n:
                self.suffix.append(extend(self.suffix[-1],prices,mask))
            if self.suffix[n] >> t & 1:
                self.rows.append((n,t))

    def draw(self, rng, weights, trace=None):
        n,t = rng.choice(self.rows)
        extra = n-len(self.required)
        if trace is not None:
            trace.group(len(self.rows), extra)
        result = []
        for j in range(n):
            loc,ids = (-1,self.members) if j<extra else self.required[j-extra]
            bits = self.suffix[n-j-1]
            choices = [i for i in ids if PRICE[i]<=t and bits >> (t-PRICE[i]) & 1]
            i = rng.choices(choices,[weights[k] for k in choices])[0]
            t -= PRICE[i]
            result.append((loc,i))
        return result


def witnesses(layout, tiles, facts, closed, *, seconds=.48, cancelled=lambda:False,
              trace=None, attempts=512, limit=80, categories=()):
    """Construct examples only. No claim of calibrated sampling or completeness."""
    from .bank import Bank
    deadline = monotonic()+seconds
    plan = Plan(facts)
    if not any(s.axis in (2,3,5) for s in plan.scopes) or any(t.get("region") or "topCell" in t for t in tiles):
        return []
    available,fixed = pools(tiles,facts)
    anchors = []
    for t in tiles:
        if t.get("w") and not t.get("dashed"):
            continue
        ids = [i for i in available if ITEMS[i][0] not in closed and ITEMS[i][1] not in categories
               and (not t.get("q") or t["q"]==ITEMS[i][0])
               and (not t.get("c") or t["c"]==ITEMS[i][1])
               and t.get("itemId",i)==i]
        if not ids:
            return []
        anchors.append((t["x"],t["y"],ids))
    # Closed grades may occur only at previously observed positions.
    hidden = {i for i in available if ITEMS[i][0] not in closed and ITEMS[i][1] not in categories}
    if closed and any(not t.get("q") for t in tiles):
        return []
    # Condition disjoint groups first. The final likelihood still checks
    # every constraint, including sums crossing the selected axis.
    axis = max((3,5,2),key=lambda a:sum(s.axis==a for s in plan.scopes))
    groups = []
    used = set()
    for scope in plan.scopes:
        if scope.axis!=axis:
            continue
        members = {i for i in available if scope.includes(ITEMS[i])}
        required = [(loc,ids) for loc,ids in fixed if members.issuperset(ids)]
        group = Group(scope,sorted(members & hidden),required,
                      facts.get(8201+scope.number) if axis==2 else None)
        if not group.rows:
            return []
        groups.append(group)
        used.update(members)
    other = [(loc,[i for i in ids if i not in used]) for loc,ids in fixed]
    other = [(loc,ids) for loc,ids in other if ids]
    filler = sorted(hidden-used)
    if not groups or not filler:
        return []
    free = free_mask([t for t in tiles if t.get("w") and not t.get("dashed")])
    required_area = max(1,(FULL^free).bit_length())
    rng = Random(92177) if trace is None else trace
    weights = layout.freq.tolist()
    counts = [facts.get(8202+j) for j in range(len(GRADES))]
    # Shape buckets avoid scanning all items at each unoccupied cell.
    buckets = {}
    for i in filler:
        _,_,w,h,_ = ITEMS[i]
        buckets.setdefault((GRADE[i],w,h),[]).append(i)
    options = [(g,w,h,MASK[ids[0]],sum(weights[i] for i in ids),ids)
               for (g,w,h),ids in buckets.items()]
    reserved = sum(1 << (x + 12*y) for x,y,_ in anchors)
    if reserved & ~free or reserved.bit_count() != len(anchors):
        return []
    paths = []
    for attempt in range(attempts):
        if cancelled() or monotonic()>=deadline or len(paths)>=limit:
            break
        if trace is not None:
            trace.begin()
        drawn = [pair for group in groups for pair in group.draw(rng,weights,trace)]
        drawn.extend((loc,rng.choices(ids,[weights[i] for i in ids])[0]) for loc,ids in other)
        # Reserve all other starts until their own rectangles are drawn.
        remaining = free & ~reserved
        for x,y,ids in anchors:
            loc = x + 12*y
            remaining |= 1 << loc
            opts = []
            for i in ids:
                if i in used:
                    continue
                w,h = ITEMS[i][2:4]
                if positions(remaining,w,h) & (1 << loc):
                    opts.append(i)
            if not opts:
                break
            i = rng.choices(opts,[weights[k] for k in opts])[0]
            drawn.append((loc,i))
            remaining ^= MASK[i]<<loc
        if remaining==free and anchors:
            continue
        if len(drawn) != sum(loc<0 for loc,_ in drawn)+len(fixed)+len(anchors):
            continue
        left = list(counts)
        for _,i in drawn:
            g = GRADE[i]
            if left[g] is not None:
                left[g] -= 1
        if any(v is not None and v<0 for v in left):
            continue
        path = [(loc,i) for loc,i in drawn if loc>=0]
        missing = sorted((i for loc,i in drawn if loc<0),key=lambda i:-AREA[i])
        for i in missing:
            bits = positions(remaining,*ITEMS[i][2:4])
            if not bits:
                break
            loc = choose_bit(bits,rng)
            remaining ^= MASK[i]<<loc
            path.append((loc,i))
        if len(path)!=len(drawn):
            continue
        target = min(120,max(required_area,round(rng.gauss(*layout.occupancy))))
        profile = rng.choice(layout.profiles)
        if trace is not None:
            trace.filling(required_area)
        while remaining:
            occupied = FULL^remaining
            need = sum(n or 0 for n in left)
            if occupied.bit_count()>=target and not need and packed_prefix(occupied):
                break
            loc = (remaining & -remaining).bit_length()-1
            room = remaining.bit_count()
            choices = []
            masses = []
            for g,w,h,mask,weight,ids in options:
                due = left[g]
                if due==0 or room-w*h < need-int(due is not None):
                    continue
                if loc%12+w>12 or (mask<<loc)&remaining != mask<<loc:
                    continue
                choices.append(ids)
                masses.append(weight*(max(.1,profile[g]) if due is None else 3*due))
            if not choices:
                break
            ids = rng.choices(choices,masses)[0]
            i = rng.choices(ids,[weights[k] for k in ids])[0]
            if trace is not None:
                trace.fill(choices, i, left, occupied)
            path.append((loc,i))
            remaining ^= MASK[i]<<loc
            if left[GRADE[i]] is not None:
                left[GRADE[i]] -= 1
        if (not any(left) and (FULL^remaining).bit_count()>=target and packed_prefix(FULL^remaining)):
            paths.append(tuple(sorted(path)))
            if trace is not None:
                trace.complete(paths[-1], (FULL^remaining).bit_count())
    if not paths:
        return []
    if trace is None:
        paths = list(dict.fromkeys(paths))
    ids = np.full((len(paths),max(map(len,paths))),len(ITEMS),dtype=int)
    at = np.full_like(ids, -1)
    for j,row in enumerate(paths):
        at[j,:len(row)] = [loc for loc,_ in row]
        ids[j,:len(row)] = [i for _,i in row]
    likelihood = plan.final_weights(Bank(ids), tiles, closed=closed, categories=categories, at=at)
    if trace is not None:
        trace.validate(likelihood)
    valid = likelihood>0
    return [row for row,ok in zip(paths,valid) if ok]


def compatible_preview(previous, token):
    """Filter independent old layout blocks for a stricter numeric observation.

    Only a display preview. Never append old draws to a new posterior or use
    it for a card, a bid or training. A changed board must be solved afresh.
    """
    if not previous:
        return
    (room, before), src, weights = previous
    venue, after = token
    if room != venue or before[:2] != after[:2] or before[3:] != after[3:]:
        return
    old, new = set(before[2]), set(after[2])
    if not old < new or not len(weights) or len(weights) % 12:
        return
    added = dict(new - old)
    if any(not 8102 <= k < 8600 for k in added):
        return
    from copy import copy
    from .posterior import quantiles
    bank = copy(src)
    bank.facts = {}
    w = weights * Plan(added).likelihood(bank, final=True)
    if w.sum() <= 0:
        return
    w /= w.sum()
    layouts = w.reshape(-1, 12).sum(1)
    if w @ w > 1/32 or layouts @ layouts > 1/12:
        return
    return dict(label="筛选旧样本", values=quantiles(bank.total,w,(.1,.25,.5,.9)))


class Support:
    """One immutable summary for the currently failed observation only."""
    def __init__(self):
        self.previous = None
        self.token = self.worker = None
        self.result = [None]

    def remember(self, token, post):
        src = post.get("source") if post else None
        if src is not None and post.get("ordered") and not post.get("gradeGuide"):
            self.previous = token, src, post["w"]

    def cancel(self):
        self.token = None
        self.result = [None]

    def get(self, token, layout, *, background=False):
        if self.token == token:
            return self.result[0]
        from threading import Thread
        closed, rows, pairs = token[1][:3]
        facts = dict(pairs)
        tiles = [dict(row) for row in rows]
        self.token = token
        ticket = self.result = [{}]
        previous = self.previous if background else None

        def proof():
            try:
                ticket[0] = evidence_floor(tiles,facts,closed)
            except ValueError as exc:
                ticket[0] = dict(conflict=str(exc))

        if not background:
            proof()
            if not ticket[0].get("groups") or not layout:
                return ticket[0]

        def work():
            if background:
                proof()
            summary = ticket[0]
            if previous and self.result is ticket and not summary.get("conflict"):
                preview = compatible_preview(previous, token)
                if preview and preview["values"][0] >= summary.get("floor", 0):
                    ticket[0] = summary = dict(summary, preview=preview)
            if self.result is not ticket or not summary.get("groups") or not layout:
                return
            try:
                from .service import Evidence
                reveal = Evidence.reveal_from_key(token[1])
                paths = witnesses(layout,tiles,facts,closed,categories=reveal.explicit,
                                  cancelled=lambda:self.result is not ticket)
                if paths and reveal.counts:
                    paths = [row for row in paths if all(
                        sum(ITEMS[i][1] == cat for _,i in row) == n for cat,n in reveal.counts)]
                if paths and self.result is ticket:
                    amounts = sorted(sum(ITEMS[i][-1] for _,i in row) for row in paths)
                    if amounts[0]>=summary['floor']:
                        ticket[0] = dict(summary,examples=len(paths),low=amounts[0],high=amounts[-1])
            except (ValueError,ArithmeticError,IndexError):
                # Example generation is optional. Preserve the independent floor.
                return
        self.worker = Thread(target=work,daemon=True,name="catalogue-examples")
        self.worker.start()
        return ticket[0]
