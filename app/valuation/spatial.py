"""Conditional, non-overlapping 12 by 10 catalogue layouts. Only visible data are fixed."""
from valuation.work import checkpoint
from .ordered import PartitionLimit, SearchExhausted
from functools import lru_cache
from random import Random
from bisect import bisect_right
import numpy as np
from grid_geometry import W, H, FULL, rect, free_mask, starts_at
from game_rules import GRADES
from clue_limits import count_limits
def vacancies(tiles):
    """Only fully observed empty rows below the last known occupied row are
    treated as a possible tail. A hole within a row is still uncertain."""
    free=free_mask(tiles)
    last=(FULL^free).bit_length()
    end=min(120,((last+W-1)//W)*W)
    return free&((1<<end)-1),120-end

def scan_gap(tiles,*,complete=False):
    """Count row-major suffix including the unfinished last row. Mark any
    vacant cell preceding a later known 1x1, a necessary first-fit test."""
    if not tiles or any(not t.get('w') or t.get('region') or (not complete and t.get('q') not in ('C','B','A')) for t in tiles):return
    free=free_mask(tiles);end=(FULL^free).bit_length()
    inside=free&((1<<end)-1)
    if not inside:return
    last=max((t['y']*W+t['x'] for t in tiles if t['w']==t['h']==1),default=0)
    needed=inside&((1<<last)-1)
    return inside,120-end,needed

@lru_cache(256)
def starts(w,h):
    return rect(0,0,W-w+1,H-h+1)
def positions(free,w,h):
    # A bit survives iff every cell of its oriented rectangle is free.
    # Keep rows that can be covered even when a rectangle cannot START
    # there. Applying starts() before shifting clipped the bottom h-1 rows.
    if w <= 4 and h <= 4:
        line = free
        if w >= 2:
            line &= free >> 1
        if w >= 3:
            line &= (line if w == 4 else free) >> 2
        m = line
        if h >= 2:
            m &= line >> W
        if h >= 3:
            m &= (m if h == 4 else line) >> (2*W)
        return m & starts(w,h)
    line=free
    for i in range(1,w):line&=free>>i
    m=line&starts(w,h)
    for i in range(1,h):m&=line>>(W*i)
    return m
@lru_cache(2048)
def covers(x,y,w,h):
    return sum(1<<(j*W+i)for i in range(max(0,x-w+1),min(W-w,x)+1)for j in range(max(0,y-h+1),min(H-h,y)+1))
_BYTE_POS = tuple(tuple(i for i in range(8) if b & (1<<i)) for b in range(256))


def choose_bit(bits,rng):
    # Select a uniformly distributed set bit by splitting the bitset.
    rank=rng.randrange(bits.bit_count())
    low=0
    for n, mask in ((64, 0xffffffffffffffff), (32, 0xffffffff), (16, 0xffff), (8, 255)):
        left=(bits & mask).bit_count()
        if left<=rank:
            bits>>=n
            low+=n
            rank-=left
    return low + _BYTE_POS[bits & 255][rank]


@lru_cache(128)
def six_counts(prices, mean, cap):
    """Necessary catalogue support. Unlimited repeats give a safe superset."""
    if not prices or any(v <= 0 or v % 50 for v in prices):
        return tuple(range(1,cap+1))
    if mean < min(prices) or mean > max(prices):
        return ()
    bits = 1
    feasible = []
    for n in range(1,cap+1):
        prev, bits = bits, 0
        for price in prices:
            bits |= prev << (price//50)
        tick = round(n*mean/50)
        if abs(tick*50-n*mean) <= .0051*n and (bits >> tick) & 1:
            feasible.append(n)
    return tuple(feasible)


def six_guide(items, facts, closed):
    if closed or not facts.get(8519) or facts.keys()-{8001,8519}:
        return ()
    high = facts.get(8001,'Z')
    grades = GRADES[:GRADES.index(high)+1] if high in tuple(GRADES) else GRADES
    prices = tuple(sorted({v for g,_,w,h,v in items if w*h==6 and g in grades}))
    counts = six_counts(prices, facts[8519], 20)
    # Target only difficult integer means where rounding alone leaves
    # impossible small denominators. Preserve the other proposal streams.
    if counts and counts[0]>=4 and min(count_limits(facts)[6], default=21)<counts[0]:
        return counts
    return ()


def counts_fit(limits,used,left):
    need=0
    for area,nums in limits.items():
        current=used.get(area,0)
        n=next((v for v in nums if v>=current),None)
        if n is None:return False
        need+=n-current
    return need<=left

def draw_idx(cum,rng):
    return bisect_right(cum,rng.random()*cum[-1])
class _MarkerBudget(Exception):
    pass


@lru_cache(3)
def _marker_graph(layout, marks, available, tilt):
    """Sum all packed suffixes with precisely one anchor per unknown item.

    Grades and the number of items are fixed. Per-grade normalizers and
    ordering multiplicities therefore cancel. The only nonconstant masses
    are catalogue frequencies, the occupancy law and the reversible tilt.
    """
    from .ordered import ORIGINS, SHAPES

    labels = {1 << (y*W+x): (q,c) for q,c,x,y,_ in marks}
    required = sum(labels)
    end = ((FULL ^ available) | required).bit_length()
    moves = [[] for _ in ORIGINS]
    cover = [[] for _ in ORIGINS]
    factors = dict(tilt)
    for pos, options in enumerate(ORIGINS):
        for shape, bits in options:
            marker = bits & required
            if not starts_at(bits, marker) or bits & ~available:
                continue
            grade, category = labels[marker]
            pool = layout.pool(grade, category, SHAPES[shape])
            if not pool:
                continue
            row = pool[0]
            area = bits.bit_count()
            mass = row[3] * factors.get(area, 1.)
            moves[pos].append((bits, mass, (row,pos), grade, area))
            m = bits
            while m:
                bit = m & -m
                cover[bit.bit_length()-1].append(bits)
                m ^= bit

    graph = {}
    interior = ((1 << end)-1) & ~required
    visits = 0

    @lru_cache(None)
    def solve(m):
        nonlocal visits
        visits += 1
        if not visits % 512:
            checkpoint()
            if visits >= 65536:
                raise _MarkerBudget
        pos = (m & -m).bit_length()-1 if m else W*H
        if pos >= end:
            return float(layout.occupancy_weight(pos)) if m.bit_count() == W*H-pos else 0.
        # Reject stranded cells near the frontier before expanding a branch.
        test = m & interior & ((1 << (pos+W+1))-1)
        while test:
            bit = test & -test
            for bits in cover[bit.bit_length()-1]:
                if not bits & ~m:
                    break
            else:
                return 0.
            test ^= bit
        choices = []
        total = 0.
        for bits, mass, entry, grade, area in moves[pos]:
            if bits & ~m:
                continue
            child = m ^ bits
            z = solve(child) * mass
            if z:
                total += z
                choices.append((total,child,entry,grade,area))
        if choices:
            graph[m] = choices
        return total

    try:
        solve(available)
    except _MarkerBudget:
        # No sampling from a partially enumerated partition.
        return {}
    finally:
        solve.cache_clear()
    return graph


def _marked_paths(layout, reserved, marks, free, grade_area, fixed_area, limits, start_counts, n, seed):
    # A fractional size mean often admits only every d-th object count.
    # Give small denominators representation, then undo the proposal
    # factor for each drawn rectangle, even on a tied size.
    tilt = tuple((a, max(.35, 1./nums[0])) for a,nums in limits.items()
                 if nums and nums[0] > 1)
    available = free | sum(1 << (W*y+x) for _,_,x,y,_ in marks)
    graph = _marker_graph(layout, tuple(marks), available, tilt)
    if not graph:
        return None
    rng = Random(seed)
    goals = {g: total-fixed_area[g] for g,total in grade_area.items()}
    paths, weights = [], []
    for attempt in range(n*24):
        if not attempt % 32:
            checkpoint()
        path = reserved.copy()
        remaining = goals.copy()
        used = start_counts.copy()
        m = available
        while m in graph:
            options = graph[m]
            u = rng.random() * options[-1][0]
            for mass, child, entry, grade, area in options:
                if mass > u:
                    break
            path.append(entry)
            m = child
            if grade in remaining:
                remaining[grade] -= area
                if remaining[grade] < 0:
                    break
            if area in used:
                used[area] += 1
        else:
            if any(remaining.values()) or any(k not in limits[a] for a,k in used.items()):
                continue
            weight = 1.
            for a, factor in tilt:
                weight /= factor ** (used[a] - start_counts[a])
            weights.append(weight)
            paths.append(path)
            if len(paths) == n:
                break
    return (paths, weights) if paths else None


class Layouts:
    # Opt in on a separate replay bank before filling its proposal cache.
    count_strata = False
    def __init__(self,items,*,profiles,freq,occupancy):
        self.items=items
        self.profiles=list(profiles)
        self.freq=freq
        self.occupancy=occupancy
        self.empty=len(items)
        self.shapes=sorted(set((r[2],r[3])for r in items))

    def occupancy_weight(self,area):
        center,width=self.occupancy
        return np.exp(-.5*((area-center)/width)**2)

    def continuation(self):
        """Probability of one more S after an S, not the chance of the first S.

        Positive boxes contribute k-1 continuations and one stop. Jeffreys'
        Beta(1/2,1/2) smoothing gives unseen counts support. No partial boards
        or repeated frame observations enter this estimate.
        """
        counts=[row[3] for row in self.profiles]+list(getattr(self,'s_counts',()))
        return (.5+sum(max(0,k-1) for k in counts))/(1+sum(counts))

    @lru_cache(4096)
    def areas(self,g,n):
        """Bit i is set iff n catalogue items of grade g can occupy i cells."""
        if n<0:return 0
        if not n:return 1
        prev=self.areas(g,n-1)
        mask=0
        for w,h,*_ in self.pool(g):
            mask|=prev<<(w*h)
        return mask&((FULL<<1)|1)

    def area_counts(self,g,remaining,capacity,known):
        if not 0<=remaining<=capacity:return []
        return [known+j for j in range(remaining+1) if self.areas(g,j)>>remaining&1]

    @lru_cache(512)
    def pool(self,q,c=None,wh=None):
        d={}
        # Keep denominators over an entire grade intact. Exclude revealed
        # categories only when assigning an unlabelled physical footprint.
        exclude = getattr(self,"complete_categories",()) if wh and not c else ()
        for i,(g,k,w,h,price)in enumerate(self.items):
            if g==q and k not in exclude and (not c or k==c) and (not wh or wh==(w,h)):
                d.setdefault((w,h),[]).append(i)
        rows=[]
        for (w,h),idx in d.items():
            weights=self.freq[idx]
            rows.append((w,h,rect(0,0,w,h),float(weights.sum()),tuple(idx),weights.cumsum().tolist()))
        return rows
    @lru_cache(48)
    def splits(self,q,w,h):
        """Exact covers of a small ambiguous rectangle, in catalogue orientation."""
        # Bound actual enumeration rather than rejecting a whole region by area.
        shapes=self.pool(q)
        total=sum(shape[3] for shape in shapes)
        results=[]
        def visit(free,path,weight):
            if len(results)>=4096:raise PartitionLimit('分格组合过多，等待刷新')
            if not free:
                results.append((path,weight));return
            first=(free&-free).bit_length()-1
            y,x=divmod(first,W)
            for sw,sh,bits,mass,_,_ in shapes:
                if x+sw>w or y+sh>h:continue
                area=bits<<first
                if area&free==area:
                    visit(free^area,path+((x,y,sw,sh),),weight*mass/total)
        visit(rect(0,0,w,h),(),1.)
        return tuple(results)

    def sample_regions(self,tiles,closed,facts,n,rep,proposal=None,seed=259831):
        # Do not force a single split. Integrate over alternative partitions
        # using the existing grade-specific shape prior and all known counts.
        regions=[t for t in tiles if t.get('region')]
        fixed=[t for t in tiles if not t.get('region')]
        free_mask(tiles)
        configs=[(fixed,1.)]
        for r in regions:
            q=r['q']
            variants=self.splits(q,r['w'],r['h'])
            nxt=[]
            for parts,prob in variants:
                items=[dict(q=q,x=r['x']+x,y=r['y']+y,w=w,h=h) for x,y,w,h in parts]
                for previous,prior in configs:
                    if len(nxt)>=4096:raise PartitionLimit('多处格线暂时不清，等待刷新')
                    nxt.append((previous+items,prior*prob))
            # Limit exceptional combinations, never silently use only the first split.
            configs=nxt
        limits=count_limits(facts)
        def valid(parts):
            if limits:
                fixed=[t for t in parts if t.get('w')]
                used={area:sum(t['w']*t['h']==area for t in fixed) for area in limits}
                # Only use a tight upper limit when unopened qualities have
                # known counts, or all counts are fixed by the total.
                total=facts.get(8201,120)
                if closed.issuperset('CBA') and 8205 in facts and not any(
                    t.get('q') not in closed for t in parts) and 8001 not in facts and not any(
                    facts.get(k,0) for k in (8105,8305,8504)):
                    total=min(total,len(parts)+facts[8205]+facts.get(8206,0))
                if not counts_fit(limits,used,total-len(fixed)):return False
            if 8201 in facts and len(parts)>facts[8201]:return False
            for j,q in enumerate(GRADES):
                if 8202+j in facts:
                    count=sum(t.get('q')==q for t in parts)
                    if count>facts[8202+j] or (q in closed and count!=facts[8202+j]):return False
            return True
        configs=[(parts,w) for parts,w in configs if valid(parts)]
        if not configs:raise ValueError('可行分格与已知件数冲突')
        prob=np.array([w for _,w in configs]);prob/=prob.sum()
        # Stratified allocation, with at least one draw per partition where possible.
        minimum=int(len(configs)<=n)
        points=(np.arange(n)+.5)/n
        if minimum:
            counts=np.ones(len(configs),int)
            left=n-len(configs)
            if left:counts+=np.bincount(np.searchsorted(prob.cumsum(),(np.arange(left)+.5)/left),minlength=len(configs))
        else:
            counts=np.bincount(np.searchsorted(prob.cumsum(),points),minlength=len(configs))
        arrays=[]
        for j,((parts,_),k) in enumerate(zip(configs,counts)):
            if not k:continue
            branch={"partition": True,"physical":True} if proposal and proposal.get("physical") else None
            try:ids,weight,pos=self.sample(parts,closed,facts,int(k),rep,seed=seed+1+j,proposal=branch)
            except SearchExhausted:
                continue
            arrays.append((ids,weight*((prob[j]*n/k) if minimum else 1.),pos))
        if not arrays:raise SearchExhausted('分格后暂无可行摆法')
        if proposal and proposal.get('physical'):proposal.update(ordered=True,minimum=0)
        cols=max(x.shape[1] for x,_,_ in arrays)
        def padded(a,fill):
            return np.pad(a,((0,0),(0,cols-a.shape[1])),constant_values=fill)
        return (np.vstack([padded(x,self.empty) for x,_,_ in arrays]),
                np.concatenate([w for _,w,_ in arrays]),
                np.vstack([padded(x,-1) for _,_,x in arrays]))

    def sample(self,tiles,closed,facts,n=224,rep=12,seed=259831,proposal=None):
        closed=frozenset(closed)
        if any(t.get('region') for t in tiles):
            return self.sample_regions(tiles,closed,facts,n,rep,proposal,seed)
        rng=Random(seed);free=free_mask(tiles)
        fixed=[];marks=[];observed=[0]*5;occ=0
        for t in tiles:
            g=t.get('q');c=t.get('c');x,y=t['x'],t['y']
            if 'itemId' in t:
                code=t['itemId']
                if not 0<=code<len(self.items):raise ValueError('藏品编号超出图鉴')
                grade,cat,w,h,_=self.items[code]
                if ((g and g!=grade) or (c and c!=cat) or (t.get('w'),t.get('h'))!=(w,h)):
                    raise ValueError('图标与轮廓不符')
                g=grade
            if g in closed and not t.get('w'):raise ValueError('已揭示轮廓未读全')
            if g:observed[GRADES.index(g)]+=1
            if t.get('w'):
                w,h=t['w'],t['h'];fixed.append((g,c,x,y,(w,h)));occ+=w*h
            else:marks.append((g,c,x,y,None))
        if len(tiles)>120:raise ValueError('格盘异常')
        # Closed grades are exact, including zero. Other counts remain uncertain.
        exact={g:observed[i]for i,g in enumerate(GRADES)if g in closed}
        for i,g in enumerate(GRADES):
            k=8202+i
            if k in facts:
                v=int(facts[k])
                if v<observed[i] or (g in exact and exact[g]!=v):raise ValueError(g+' 级件数与轮廓冲突')
                exact[g]=v
        high=facts.get(8001)
        if high in list(GRADES):
            for g in GRADES[GRADES.index(high)+1:]:
                i=GRADES.index(g)
                if observed[i] or exact.get(g,0)>0:raise ValueError('最高品质与格盘冲突')
                exact[g]=0
        # An explicit positive clue takes precedence over missing tails in the 8 examples.
        lower=observed[:]
        for j,g in enumerate(GRADES):
            if (high==g) or facts.get(8301+j,0)>0 or (j>0 and facts.get(8101+j,0)>0) or (j>1 and facts.get(8500+j,0)>0):
                lower[j]=max(lower[j],1)
            if g in exact and exact[g]<lower[j]:raise ValueError(g+' 级数量矛盾')
        locked={(t['x']+t['y']*W):t['itemId'] for t in tiles if 'itemId' in t}
        reserved=[]
        for g,c,x,y,wh in fixed:
            if g:
                pool=self.pool(g,c,wh)
                if not pool:raise ValueError('品质、品类与尺寸冲突')
                item=pool[0]
                if x+y*W in locked:
                    j=locked[x+y*W]
                    if j not in item[4]:raise ValueError('图标与轮廓不符')
                    item=(*item[:4],(j,),[1.])
                reserved.append((item,x+y*W))
        need=[s for s in fixed if not s[0]]+marks
        whole=facts.get(8201)
        if whole is not None and not len(tiles)<=whole<=120:raise ValueError('全箱件数矛盾')
        # An uncoloured contour already occupies an item slot. With all
        # common-grade counts fixed, reserve enough rare slots *before*
        # rejecting a draw against the number of visible objects. Historical
        # profiles inform unseen extras, not the maximum number on this board.
        min_rare=0
        if need and all(g in exact for g in 'CBA'):
            min_rare=max(0,len(tiles)-sum(exact[g] for g in 'CBA'))
        # Distinct revealed items already consume capacity. Reserve additional
        # slots implied by exact areas and by the catalogue of remaining shapes.
        grade_area={GRADES[j]:int(facts[8101+j]) for j in range(1,5) if 8101+j in facts}
        fixed_area={g:sum(wh[0]*wh[1] for q,_,_,_,wh in fixed if q==g) for g in grade_area}
        fixed_count={g:sum(q==g for q,*_ in fixed) for g in grade_area}
        feasible={}
        for g,total in grade_area.items():
            j=GRADES.index(g)
            if g in closed:continue  # the final signal check handles contradictory closed clues
            # A visible ungraded rectangle can itself be part of this
            # grade's remaining area. Only the upper bound changes here;
            # actual placement and exact area checks are still mandatory.
            remaining = total - fixed_area[g]
            capacity = W * H - occ
            if remaining > capacity:
                capacity += sum(
                    w * h for q, c, _, _, (w, h) in fixed
                    if not q and self.pool(g, c, (w, h))
                )
            candidates = self.area_counts(g, remaining, capacity, fixed_count[g])
            feasible[g]=[k for k in candidates if k>=lower[j] and exact.get(g,k)==k]
            if not feasible[g]:raise ValueError('占格与已知件数或轮廓冲突')
            lower[j]=min(feasible[g])
            if len(feasible[g])==1:exact[g]=lower[j]
        # Both venues use the same spatial proposals and the same path
        # materializer. Under a size equality, solve anchored CB boards
        # jointly below before reverting to the ordinary anchored proposal.
        if proposal is not None and proposal.get("confirmed") and closed in (frozenset("CB"),frozenset("CBA")) and not need and tiles:
            if getattr(self,"wide",False) and (FULL^free).bit_length()-occ>=16 and not grade_area.keys()-closed:
                from .wide import wide
                paths,weights,minimum=wide(self,reserved,observed,closed,free,exact,lower,whole,feasible,n,seed)
            else:
                from .ordered import plan
                paths,weights,minimum=plan(self,reserved,observed,closed,free,exact,lower,whole,feasible,grade_area,n,seed)
            proposal.update(ordered=True,minimum=minimum)
            return self.materialize(paths,weights,rep,seed)
        # For an explicit area on a hidden grade the remaining-area sampler
        # below conditions each draw on the residual. Post-filtering on that
        # area after packing can leave only one effective layout.
        anchored_cb=(closed==frozenset("CB") and getattr(self,"full_counts",False)
                     and not grade_area.keys()-closed)
        anchored_cba=closed==frozenset("CBA") and all(t[4] for t in need)
        from .counts import CountPrior, stratified
        paths=[];weights=[]
        # Packed bitsets allow the same shape to have different legal positions
        # for boards of identical total area. Leave unused cells unoccupied.
        room=free.bit_count()
        limits=count_limits(facts)
        # A single marked cell still needs its enclosing footprint, which
        # the unanchored six-cell proposal cannot decide independently.
        guide=() if marks else six_guide(self.items, facts, closed)
        # For each constrained area, how many more pieces are mandatory?
        # Placing one item changes only that area's contribution. Reuse
        # these exact residual counts for every orientation and layout.
        deficits={a:[next((v-i for v in nums if v>=i),121) for i in range(122)]
                  for a,nums in limits.items()}
        start_counts={area:sum(wh[0]*wh[1]==area for *_,wh in fixed) for area in limits}
        if limits and not counts_fit(limits,start_counts,room+len(marks)):
            raise ValueError('占格均价与格盘冲突')
        # Only a separately established total licenses the complete-marker
        # partition. Never assume that a dense set of dots covers the box.
        all_counts = len(exact)==len(GRADES) and sum(exact.values())==len(tiles)
        if (marks and (whole==len(tiles) or all_counts) and sum(observed)==len(tiles)
                and proposal and proposal.get("physical")):
            result = _marked_paths(self,reserved,marks,free,grade_area,fixed_area,
                                   limits,start_counts,n,seed)
            if result is not None:
                proposal.update(ordered=True, minimum=0)
                return self.materialize(*result,rep,seed)
        # Competing packing hypotheses on an R2 board. Keep the ordinary
        # empty-space prior as well. Never force a grade into every gap.
        interior,tail=vacancies(tiles)
        gap=scan_gap(tiles,complete=True) if closed==frozenset('CBA') else None
        scan=bool(gap and gap[2])
        dense=(closed==frozenset('CB') and bool(interior)
               and (120-room)>=60)
        capacity=room+len(tiles)
        minimum=len(tiles)
        if limits:
            required=sum(next((v-n0 for v in limits[area] if v>=n0),121)
                         for area,n0 in start_counts.items())
            minimum=max(minimum,len(fixed)+required)
        if all(g in exact for g in "CBA"):
            minimum=max(minimum,sum(exact[g] for g in "CBA")+min_rare)
        law=CountPrior(self,observed,exact,lower,feasible,capacity-sum(observed))
        minimum-=sum(observed)
        total=None if whole is None else whole-sum(observed)
        if proposal and proposal.get("quality") and not closed and not marks and not grade_area and not limits:
            from .quality import project
            paths,weights=project(self,law,reserved,need,free,minimum,total,n,seed,proposal)
            return self.materialize(paths,weights,rep,seed,proposal["pilot"])
        # A raw diagnostic of an unconfirmed grade closure retains both
        # occupancy hypotheses. Never fit an area bridge to only one of them.
        if (proposal is not None and not proposal.get("partition") and limits and not anchored_cba
            and (proposal.get("physical") or not grade_area.keys()-closed)):
            from .conditioned import propose as conditioned, Budget
            from .constraints import Plan
            pricing=Plan(facts)
            pivots=[s for s in pricing.scopes if s.axis==5 and s.mean]
            if pivots:
                # A marked grade has not consumed an entire physical
                # rectangle. Restore it to the count law, then condition
                # the actual covering footprint on its grade and category.
                unplaced = [g for g,cat,x,y,wh in marks if g]
                latent=law
                if unplaced:
                    placed=[v-unplaced.count(g) for g,v in zip(GRADES,observed)]
                    latent=CountPrior(self,placed,exact,lower,feasible,capacity-sum(placed))
                delta=len(unplaced)
                try:
                    first=max(pivots,key=lambda s:s.number)
                    others=[s for s in pivots if s!=first] if pricing.crossed else []
                    paths,weights=conditioned(self,first,latent,
                        reserved,need,free,minimum+delta,None if total is None else total+delta,n,seed,proposal,others,{g:v for g,v in grade_area.items() if g not in closed},
                        empty_sizes={s.number for s in pricing.scopes if s.axis==5 and s.mean==0})
                except Budget:
                    pass
                else:
                    return self.materialize(paths,weights,rep,seed,proposal.get("pilot"))
        if proposal and proposal.get("confirmed") and need and (anchored_cb or anchored_cba):
            from .ordered import plan
            anchors=[(rect(x,y,*(wh or (1,1))),g,c,bool(wh)) for g,c,x,y,wh in need]
            placed=observed.copy()
            for g,c,x,y,wh in marks:
                if g:placed[GRADES.index(g)]-=1
            open_mask=free | sum(a[0] for a in anchors)
            # Marker positions can rule out most permutations. Use the full
            # live refinement budget for this proposal on the first pass.
            budget=896 if n==224 else n
            paths,weights,minimum=plan(self,reserved,placed,closed,open_mask,exact,lower,whole,
                         feasible,grade_area,budget,seed,markers=anchors)
            proposal.update(ordered=True,minimum=minimum)
            return self.materialize(paths,weights,rep,seed)
        if proposal and proposal.get('physical') and (tiles or facts or closed):
            from .neutral import propose
            from .conditioned import Budget
            try:
                paths,weights=propose(self,observed,exact,lower,feasible,grade_area,reserved,need,free,facts,whole,n,seed,proposal,packed=True)
            except Budget as exc:
                raise SearchExhausted('没有与轮廓兼容的摆法') from exc
            return self.materialize(paths,weights,rep,seed)
        # With a hidden grade subtotal the placement solver must hit
        # exact residual areas. Sample its conditional count law directly:
        # oversampling rare splits spends the subtotal search budget on
        # combinations which cannot contribute after price conditioning.
        if closed in (frozenset("CB"),frozenset("CBA")) and not grade_area.keys()-closed:
            table,prob=law.table(len(closed),minimum,total)
            indices,correction=stratified(prob,3*n,rng)
            # Stop at n successful placements without preferring low grades.
            order=np.random.default_rng(seed+7301).permutation(3*n)
            candidates=table[indices[order]]+observed
            correction=correction[order]
        else:
            candidates=law.draw(n*3,minimum,total,seed+7301)
            correction=np.ones(n*3)
        packed_count=0
        for attempt,counts in enumerate(candidates.tolist()):
            if attempt % 32 == 0: checkpoint()
            if packed_count>=n:break
            packed=dense and attempt%3==0
            remaining=sum(counts)-len(fixed)
            if limits and not counts_fit(limits,start_counts,remaining):continue
            used=start_counts.copy()
            if limits:
                needed=sum(deficits[a][k] for a,k in used.items())
            left=[counts[i]-observed[i] for i in range(5)]
            # Assign visible ungraded rectangles before drawing hidden items.
            constraints=[]
            for g,c,x,y,wh in need:
                if not g:
                    possible=[j for j in range(5) if left[j] and self.pool(GRADES[j],c,wh)]
                    if not possible:break
                    j=rng.choices(possible,weights=[left[i]for i in possible])[0]
                    left[j]-=1;g=GRADES[j]
                constraints.append((g,c,x,y,wh))
            if len(constraints)!=len(need):continue
            rest=[(g,None,None,None,None)for g,num in zip(GRADES,left)for _ in range(num)]
            rng.shuffle(rest)
            constraints+=rest
            remaining_area={g:total-fixed_area[g] for g,total in grade_area.items() if g not in closed}
            remaining_count={g:counts[GRADES.index(g)]-fixed_count[g] for g in remaining_area}
            if any(num<0 or remaining_area[g]<0 or
                   not (self.areas(g,num)>>remaining_area[g]&1)
                   for g,num in remaining_count.items()):continue
            f=free;chosen=reserved[:];ok=True;ratio=1.
            for j,(g,c,x,y,wh)in enumerate(constraints):
                if wh:
                    if g in remaining_area:
                        remaining_area[g]-=wh[0]*wh[1]
                        remaining_count[g]-=1
                        if remaining_area[g]<0 or not (self.areas(g,remaining_count[g])>>remaining_area[g]&1):
                            ok=False;break
                    chosen.append((self.pool(g,c,wh)[0],x+W*y));continue
                if x is not None:f|=1<<(x+y*W)
                options=self.pool(g,c)
                # Never use a remaining anchor as free space, and reserve one
                # cell for each as yet unplaced hidden rectangle.
                space=f.bit_count()-min(len(rest),len(constraints)-j-1)
                weighted=[];cum=[];mass=0.;remaining-=1
                raw_mass=0.
                boost=1.
                if guide and used[6]<guide[0] and x is None:
                    # Large six-cell sums often need at least one rare item.
                    # Draw that shape earlier, while a 2x3 space still fits.
                    boost=7. if g in 'SZ' else 3. if g in 'AB' else 1.6
                for o in options:
                    w,h,_,weight,_,_=o
                    area=w*h
                    if area>space:continue
                    if limits:
                        required=needed
                        if area in deficits:
                            k=used[area]
                            required+=deficits[area][k+1]-deficits[area][k]
                        if required>remaining:continue
                    if g in remaining_area:
                        rest_area=remaining_area[g]-w*h
                        if rest_area<0 or not (self.areas(g,remaining_count[g]-1)>>rest_area&1):continue
                    bits=positions(f,w,h)
                    if x is not None:bits&=1<<(x+y*W)
                    if not bits:continue
                    if packed and x is None and f&interior:
                        # Place the next unknown at the first unfilled gap
                        # whenever that shape fits. Point clues take precedence.
                        holes=f&interior
                        first=(holes&-holes).bit_length()-1
                        hit=bits&covers(first%W,first//W,w,h)
                        if hit:bits=hit
                        elif not (remaining==0 and limits):continue
                    if packed and x is None and f&interior:weight*=w*h
                    if boost!=1:
                        raw_mass+=weight
                        if area==6:weight*=boost
                    mass+=weight;cum.append(mass);weighted.append((o,bits))
                if not weighted:ok=False;break
                o,bits=weighted[draw_idx(cum,rng)];at=choose_bit(bits,rng)
                # Undo tilting within the positions legal at this step.
                # The unmodified mass includes all legal non-six options.
                if boost!=1:
                    ratio*=mass/raw_mass
                    if o[0]*o[1]==6:ratio/=boost
                if limits:
                    area=o[0]*o[1]
                    if area in deficits:
                        k=used[area]
                        needed+=deficits[area][k+1]-deficits[area][k]
                        used[area]=k+1
                if g in remaining_area:
                    remaining_area[g]-=o[0]*o[1]
                    remaining_count[g]-=1
                f^=o[2]<<at;chosen.append((o,at))
            if not ok:continue
            packed_count+=1
            # Keep the first path for normal likelihood rejection if no
            # denominator fits. An empty result is not a geometry conflict.
            if guide and paths and used[6] not in guide:continue
            # The ordered proposal changes positions, not object counts.
            # Filling every leftover cell with extra A items makes long
            # unfinished rows look like a box of high-value collectibles.
            area=120-f.bit_count()
            if not area:continue
            if scan and not need:
                # Reuse the exact sampled sizes and prices, placing unseen
                # rectangles in earliest available slots. Keep the original
                # arrangement if its rectangles cannot all be placed.
                attempt_free=free;ordered=reserved[:]
                for o,loc in chosen[len(reserved):]:
                    bits=positions(attempt_free,o[0],o[1])
                    if not bits:break
                    pos=(bits&-bits).bit_length()-1
                    ordered.append((o,pos));attempt_free^=o[2]<<pos
                if len(ordered)==len(chosen):chosen=ordered
            paths.append(chosen)
            # Broad empirical occupancy likelihood, deliberately not a full-box assumption.
            weights.append(correction[attempt]*self.occupancy_weight(area)*ratio)
        if scan and proposal is not None:
            from valuation.rare_cover import complete
            # Within the all-S hypothesis only, reserve the actual footprints.
            # Never relocate an ungraded outline or turn a point into a 1x1.
            occupied=reserved.copy()
            for _,cat,x,y,wh in need:
                pool=self.pool('S',cat,wh)
                if not wh or not pool or x+y*W in locked:break
                occupied.append((pool[0],x+y*W))
            result=None if len(occupied)!=len(tiles) else complete(self,gap[2],free,occupied,exact,lower,facts,limits,
                            start_counts,max(1,n//2),seed)
            if result:
                extra,trust=result
                proposal['cover']=(len(paths)*rep,trust)
                for path in extra:
                    paths.append(path)
                    occupied=120-room+sum(o[0]*o[1] for o,_ in path[len(fixed):])
                    weights.append(self.occupancy_weight(occupied))
        if 8103 in facts and dense and not need:
            from valuation.gap_prior import propose
            guided=propose(self,tiles,closed,facts,free,exact,lower,limits,start_counts,
                           law,reserved,max(1,n//2))
            if guided:
                # Preserve ordinary support even when only a few loose
                # placements satisfy the exact A count. Condition separately.
                if proposal is not None:proposal['split']=len(paths)
                for path,occupied in guided:
                    paths.append(path)
                    weights.append(self.occupancy_weight(occupied))
        if not paths:raise SearchExhausted('没有与轮廓兼容的摆法')
        if self.count_strata and getattr(self,"wide",False) and not (tiles or facts or closed):
            # Count frequencies already represent packed boxes. The area
            # likelihood should select layouts within each stratum only.
            from .layout_prior import restore_counts
            weights=restore_counts(paths,weights,law)
        return self.materialize(paths,weights,rep,seed)

    def materialize(self,paths,weights,rep,seed,pilot=None):
        from .sampling import materialize
        result = materialize(self,paths,weights,rep,seed,pilot)
        if result is not None:
            return result
        # Reuse price draws within catalogue buckets without recomputing layouts.
        N=len(paths)*rep
        cols=max(map(len,paths))
        result=np.full((len(paths),rep,cols),self.empty,np.uint16)
        codes=np.full((len(paths),cols),-1,np.int16)
        groups={}
        for row,path in enumerate(paths):
            for col,(o,at)in enumerate(path):
                groups.setdefault(o[4],[]).append((row,col));codes[row,col]=at
        rand=np.random.default_rng(20261213+seed-259831)
        from .counts import stratify, quantile_grid
        balanced = rep > 1 and stratify(self)
        tape = quantile_grid(rand,(sum(map(len,groups.values())),rep)) if balanced else None
        for ids,wh in groups.items():
            if balanced:
                ids=sorted(ids,key=lambda i:self.items[i][-1])
            i,j=zip(*wh)
            weight=(pilot.freq if pilot else self.freq)[list(ids)]
            if balanced:
                cdf=(weight/weight.sum()).astype(float).cumsum()
                result[i,:,j]=np.asarray(ids)[np.searchsorted(cdf/cdf[-1],tape[:len(wh)],side="right")]
                tape=tape[len(wh):]
                continue
            result[i,:,j]=rand.choice(ids,(len(wh),rep),p=weight/weight.sum())
        return result.reshape(N,cols),np.repeat(np.array(weights),rep),np.repeat(codes,rep,axis=0)
