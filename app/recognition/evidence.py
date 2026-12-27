"""Within one game, accumulate only compatible facts about the same physical tiles."""
from functools import lru_cache
from game_rules import ITEMS
from .state import Partition
from grid_geometry import rect,free_mask

def mask(t):
    return rect(t['x'],t['y'],t.get('w',1),t.get('h',1))

def stamp(t):
    return tuple(t.get(k) for k in ('x','y','w','h','q','c','region'))

def signature(tiles):
    return tuple(stamp(t) for t in sorted(tiles,key=lambda i:(i['y'],i['x'])))

@lru_cache(1500)
def bounds(q,c,w,h):
    costs=[row[4] for row in ITEMS if (not q or q==row[0]) and (not c or c==row[1])
           and (not w or (w,h)==(row[2],row[3]))]
    if costs:return min(costs),max(costs)

def checked(tiles):
    """Colour alone does not establish the boundaries inside a connected patch."""
    result=[]
    for raw in tiles:
        t=dict(raw)
        if t.pop('dashed',False):
            t.pop('w',None);t.pop('h',None)
        q,c,w,h=(t.get(k) for k in ('q','c','w','h'))
        if bounds(q,c,w,h) is None:
            if c and bounds(q,None,w,h) is not None:
                # An incompatible icon cannot poison an otherwise usable outline.
                t.pop('c')
            elif q and w and h and w*h<=9 and bounds(q,None,1,1) is not None:
                t.pop('c',None)
                t['region']=True
            else:raise ValueError('尺寸与物品表不符，重新读取轮廓')
        result.append(t)
    free_mask(result)
    return result

def interval(tiles):
    low=high=0
    for t in tiles:
        limits=bounds(t.get('q'),t.get('c'),t.get('w'),t.get('h'))
        if limits is None:return
        low+=limits[0];high+=limits[1]
    return [low,high]

def combine(previous,visible):
    """A dashed marker fixes the origin. A later outline may supply its size."""
    merged=[dict(t) for t in previous]
    free_mask(visible)
    for raw in visible:
        item=dict(raw);foot=mask(item)
        overlap=[j for j,t in enumerate(merged) if mask(t)&foot]
        if not overlap:
            merged.append(item);continue
        if len(overlap)!=1:raise ValueError('一条轮廓覆盖多件藏品')
        j=overlap[0];known=merged[j]
        if ((known['x'],known['y'])!=(item['x'],item['y']) or
            (known.get('w') and item.get('w') and mask(known)!=foot)):
            raise ValueError('新旧轮廓尺寸冲突')
        if known.get('w') and not item.get('w'):item.update(w=known['w'],h=known['h'])
        for key in ('q','c'):
            if known.get(key) and item.get(key) and item[key]!=known[key]:
                raise ValueError('同一藏品的品质或品类待核对')
            if known.get(key):item[key]=known[key]
        merged[j]=item
    free_mask(merged)
    return merged

def resolve_rare(tiles,previous,closed,reference,baseline,full_item):
    # Only use the displayed endpoints as a checksum when a single *new*
    # fully revealed item appeared, and the previously seen inventory accounts
    # exactly for BOTH old endpoints. Never force the entire box into this range.
    if not reference:return tiles
    known={(t['x'],t['y']):t for t in previous}
    start=interval(previous)
    result=list(tiles)
    for pos,t in enumerate(tiles):
        if t.get('q') not in ('S','Z') or not t.get('c'):continue
        xy=t['x'],t['y']
        old=known.get(xy)
        if old and old.get('w') and old.get('c')==t['c'] and old.get('q') in ('S','Z') and start==reference:
            result[pos]=dict(old)
            continue
        if old or not full_item or not previous or baseline!=start:continue
        if any(mask(t)&mask(p) for p in previous):continue
        if len(tiles)!=len(previous)+1:continue
        diff=(reference[0]-start[0],reference[1]-start[1])
        options=set()
        for q,c,w,h,_ in ITEMS:
            if q not in ('S','Z') or c!=t['c'] or q in closed:continue
            if t.get('w') and (w,h)!=(t['w'],t['h']):continue
            if bounds(q,c,w,h)==diff:options.add((q,w,h))
        if len(options)!=1:continue
        q,w,h=options.pop()
        corrected=dict(t,q=q,w=w,h=h)
        trial=tiles[:pos]+[corrected]+tiles[pos+1:]
        try:free_mask(trial)
        except ValueError:continue
        if interval(trial)==reference:result[pos]=corrected
    return result

def reconcile(base,visible):
    """Reconcile observations on overlapping components only. A new icon
    in the middle of an outline is not evidence for a one-cell resize."""
    old=list(base);fresh=list(visible);changed=[];kept=[]
    for prev in base:
        if not prev.get('w'):continue
        area=mask(prev)
        group=[t for t in fresh if t.get('w') and area&mask(t)]
        if not group or any(mask(t)==area for t in group):continue
        inside=all(mask(t)&area==mask(t) for t in group)
        if inside:
            complete=sum(mask(t) for t in group)==area
            if (complete and len(group)>1 and not prev.get('c') and prev.get('q') not in ('S','Z')
                and all(t.get('c') or (t.get('q') and t.get('q')==prev.get('q')) for t in group)):
                # E.g. two separate tactical glyphs instead of a green
                # highlight spanning both pieces. Do not clone its grade.
                old.remove(prev);changed.append(prev);continue
            if any(t.get('q') in ('S','Z') and prev.get('q')!=t.get('q') for t in group):
                raise ValueError('高品质标记与已有轮廓待核对')
            if any(t.get('c') and prev.get('c') and t['c']!=prev['c'] for t in group):
                raise ValueError('品类与已有轮廓待核对')
            # Keep large outlines through partial reads and isolated highlights.
            for t in group:fresh.remove(t)
            kept.append(prev)
            if len(group)==1 and group[0].get('c') and not prev.get('c'):
                t=group[0]
                if bounds(prev.get('q'),t['c'],prev['w'],prev['h']):
                    # This is a fragment of a solid glyph on the old outline.
                    fresh.append(dict(x=prev['x'],y=prev['y'],c=t['c']))
    for item in list(fresh):
        if not item.get('w'):continue
        area=mask(item)
        prior=[t for t in old if mask(t)&area]
        if not prior or any(mask(t)==area for t in prior):continue
        if len(prior)>1 and sum(mask(t)for t in prior)==area and all(t.get('w') for t in prior):
            if not item.get('c') and item.get('q') not in ('S','Z'):
                fresh.remove(item);kept.extend(prior)
            continue
        if len(prior)!=1:continue
        prev=prior[0]
        if not prev.get('w') or mask(prev)&area!=mask(prev):continue
        if mask(prev).bit_count()==1 and not prev.get('c') and prev.get('q') not in ('S','Z') and item.get('c'):
            old.remove(prev);changed.append(prev)
        elif all(not prev.get(k) or item.get(k)==prev.get(k) for k in ('q','c')) and item.get('c'):
            old.remove(prev);changed.append(prev)
    return old,fresh,changed,kept

class StableObjects:
    """Confirm additions and upgrades on two matching observations, holding
    through losses. Object identity is its footprint, never its screen order."""
    def __init__(self):
        self.confirmed=[];self.pending=None;self.baseline=None
        self.revised_points=set()
        self.replaced=[];self.retained=[]
    def observe(self,visible,closed='',reference=None,full_item=False,revise=False):
        self.replaced=[];self.retained=[];changed=[]
        visible=resolve_rare(visible,self.confirmed,closed,reference,self.baseline,full_item)
        try:
            incoming=checked(visible)
            base=list(self.confirmed)
            # Only repeated positive stroke evidence may undo a false
            # one-cell boundary. Missing dimensions alone never erase it.
            for j,t in enumerate(base):
                if ((t['x'],t['y']) in self.revised_points and t.get('w')==t.get('h')==1
                        and not t.get('region') and 'itemId' not in t):
                    base[j]={k:v for k,v in t.items() if k not in ('w','h')}
            for area in self.confirmed:
                if not area.get('region'):continue
                foot=mask(area)
                inside=[t for t in incoming if t.get('q')==area['q'] and not t.get('region')
                        and t.get('w') and mask(t)&foot==mask(t)]
                if inside and sum(mask(t) for t in inside)==foot:base.remove(area)
            if revise:base,incoming,changed,self.retained=reconcile(base,incoming)
            joined=checked(combine(base,incoming))
        except ValueError:
            self.pending=None
            raise
        if signature(joined)!=signature(self.confirmed):
            if self.pending is None:self.pending=Partition()
            if not self.pending.ready(self.confirmed,joined,[mask(t) for t in changed]):
                raise ValueError('正在复核轮廓分格' if changed else '正在确认新轮廓和品类')
            self.confirmed=joined;self.replaced=changed
            self.pending=None
        elif self.pending is not None:
            # A blank/dim frame contributes no negative evidence.
            self.pending.evidence.observe(())
            if not self.pending.evidence.counts:self.pending=None
        if reference and reference==interval(self.confirmed):self.baseline=list(reference)
        return self.confirmed

