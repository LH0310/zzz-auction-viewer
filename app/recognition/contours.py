"""Read only the grades which the progressive reveal guarantees for this round."""
import cv2 as cv
import numpy as np
from grid_geometry import rect,free_mask
from .legacy import category
from recognition.evidence import StableObjects,checked,mask,signature,combine

class ColourGap(ValueError):
    """A localized uncertain hue, distinct from conflicting outlines."""
    def __init__(self,ambiguous,strong):
        super().__init__('部分轮廓颜色不清')
        self.ambiguous=ambiguous
        self.strong=strong
        self.blocked={t['q'] for t in ambiguous}
        self.readable=[]
        self.seams=[]
    def prefix(self,target):
        prefix=''
        for q in target:
            if q in self.blocked:break
            prefix+=q
        return prefix

    def agrees(self,saved,known,closed,marks):
        # Never bridge a reset, a blank board, or a contradiction. Require
        # strong current evidence across the previously closed grades.
        if not saved or not known or not closed or len(self.ambiguous)>5:return False
        if any(t.get('region') for t in saved):return False
        old={q:sum(mask(t) for t in saved if t['q']==q) for q in closed}
        prior=sum(old.values())
        if prior.bit_count()<6:return False
        for q,foot in old.items():
            live=self.strong.get(q,0)
            if live&~foot or (live&foot).bit_count()<.8*foot.bit_count():return False
        for tile in known:
            q=tile.get('q')
            if not q:continue
            if any(g!=q and mask(tile)&bits for g,bits in self.strong.items()):return False
            if any(p['q']!=q and (1<<(p['x']+12*p['y']))&mask(tile) for p in self.ambiguous):return False
            for mark in marks:
                if not mask(tile)&mask(mark):continue
                if mark.get('q') and mark['q']!=q:return False
                if mark.get('c') and tile.get('c') and mark['c']!=tile['c']:return False
        return True

class SeamGap(ColourGap):
    def __init__(self,strong):
        super().__init__([],strong)
        self.args=('格线被遮挡，等待完整轮廓',)

def colours(cells,grades):
    h,s,v=np.moveaxis(cells,-1,0)
    bright=(s>=65)&(v>=58)
    masks={q:bright&(h>=lo)&(h<=hi) for q,lo,hi in [('C',57,88),('B',95,120),('A',126,151)] if q in grades}
    fractions={q:m.mean((2,3)) for q,m in masks.items()}
    ambiguous=[];strong={};accepted={}
    for q,score in fractions.items():
        valid=score>=.37
        strong[q]=sum(1<<(int(y)*12+int(x)) for y,x in zip(*np.where(valid)))
        for y,x in zip(*np.where((score>.19)&~valid)):
            # Artwork can occupy the centre of a tile. A second colour in
            # that artwork must not veto a clear background of another grade.
            if any(z[y,x]>=.55 for g,z in fractions.items() if g!=q):continue
            cell=masks[q][y,x]
            rim=min(a.mean() for a in (cell[:2],cell[-2:],cell[:,:2],cell[:,-2:]))
            if rim>=.66 and all(z[y,x]<.19 for g,z in fractions.items() if g!=q):
                valid[y,x]=True
                continue
            ambiguous.append(dict(x=int(x),y=int(y),q=q,pct=round(float(score[y,x])*100),rim=round(float(rim)*100)))
        accepted[q]=valid
    if ambiguous:
        problem=ColourGap(ambiguous,strong)
        problem.valid=accepted
        raise problem
    return accepted

def verified_frames(im,grades,decoded,art):
    # A dashed clue cannot close a grade. Require independent perimeter
    # evidence. A verified icon takes precedence over a generic rectangle.
    if not decoded:return []
    from recognition.overlays import rim_ok
    hsv=cv.cvtColor(im[105:405,118:478],cv.COLOR_BGR2HSV)
    occupied=0
    for t in art:occupied|=mask(t)
    result=[]
    for t in decoded:
        if not t.get('w') or t.get('dashed') or t.get('q') not in set(grades) or t.get('region'):continue
        if mask(t)&occupied:continue
        if not rim_ok(hsv,t,False):continue
        result.append(dict(t))
        occupied|=mask(t)
    return result

def panels(im,grades,art=()):
    hsv=cv.cvtColor(im[105:405,118:478],cv.COLOR_BGR2HSV)
    cells=hsv.reshape(10,30,12,30,3).transpose(0,2,1,3,4)[:,:,4:26,4:26]
    if art:
        cells=cells.copy()
        for t in art:cells[t['y']:t['y']+t['h'],t['x']:t['x']+t['w']]=0
    problem=None
    try:valid_by_grade=colours(cells,grades)
    except ColourGap as e:
        problem=e
        valid_by_grade=e.valid
    def coverage():
        return {q:sum(1<<(int(y)*12+int(x)) for y,x in zip(*np.where(v)))
                for q,v in valid_by_grade.items()}
    lum=hsv[:,:,2]
    def joined(x,y,dx):
        a=x*30;b=y*30
        edge=lum[b+5:b+25,a+27:a+34] if dx else lum[b+27:b+34,a+5:a+25].T
        line=np.median(edge,axis=0)
        # A real separator is a dark gutter between two bright outside strokes.
        return line.min()>.52*line.max()
    tiles=[]
    for q,valid in valid_by_grade.items():
        todo={(int(x),int(y))for y,x in zip(*np.where(valid))}
        while todo:
            x,y=min(todo,key=lambda t:(t[1],t[0]));todo.remove((x,y))
            group=[(x,y)]
            for a,b in group:
                for u,z in ((a+1,b),(a,b+1)):
                    if (u,z) in todo and joined(a,b,u>a):
                        todo.remove((u,z));group.append((u,z))
            w=max(a for a,b in group)-x+1;hgt=max(b for a,b in group)-y+1
            if w*hgt!=len(group) or w>3 or hgt>3:
                if problem is None:problem=SeamGap(coverage())
                problem.seams.append(dict(q=q,cells=[a+12*b for a,b in group]))
                problem.blocked.add(q)
                continue
            t=dict(x=x,y=y,w=w,h=hgt,q=q)
            glyph=category(im,t)
            if glyph:t['c']=glyph
            tiles.append(t)
    for t in art:
        if t['q'] not in grades:continue
        obj=dict(t)
        if 'c' not in obj:
            glyph=category(im,t)
            if glyph:obj['c']=glyph
        tiles.append(obj)
        if problem:problem.strong[t['q']]=problem.strong.get(t['q'],0)|mask(t)
    if problem:
        problem.readable=[t for t in tiles if t['q'] not in problem.blocked]
        raise problem
    return tiles

def geometry(tiles):
    return tuple(sorted((t.get('q',''),t['x'],t['y'],t.get('w',0),t.get('h',0)) for t in tiles))

def retain_proven(saved, solid, want, facts, other):
    """Reconcile a single fragmented read with an earlier complete footprint.

    Only a physical contradiction can trigger this. Preserve all new grades
    and labels; if two different previous rectangles could repair the read,
    let the normal revision logic handle it instead of guessing.
    """
    if not saved or not facts:
        return None
    from clue_limits import conflicts

    if not conflicts(solid,want,facts):
        return None
    footprints=[(t,mask(t))for t in solid]
    result=None
    for prior in saved:
        foot=mask(prior)
        if prior.get('region') or foot.bit_count()<=1 or prior['q'] not in want:
            continue
        pieces=[t for t,b in footprints if b&foot]
        if not pieces or (len(pieces)==1 and mask(pieces[0])==foot):
            continue
        if any(t['q']!=prior['q'] or mask(t)&~foot or t.get('c') or 'itemId'in t
               or t.get("dashed") or "topCell" in t for t in pieces):
            continue
        if any(mask(t)&foot for t in other):
            continue
        trial=[t for t,b in footprints if not b&foot]+[dict(prior)]
        if conflicts(trial,want,facts):
            continue
        if result is not None:
            return None
        result=(trial,dict(prior))
    return result


class Progressive:
    def __init__(self):
        self.saved=[];self.prev=None;self.closed='';self.confirmed=[];self.objects=StableObjects()
        self.ambiguous=0;self.deferred=[];self.recovered=[];self.rare_conflict=[]
        self.revision=None;self.candidate=[];self.replaced=[];self.retained=[]
        self.prefix_vote=None;self.measured=None
    def observe(self,im,r,facts,other,reference=None,full_item=False,disputed=(),art=()):
        self.rare_conflict=[];self.recovered=[];self.measured=None
        self.candidate=[];self.replaced=[];self.retained=[]
        try:solid=panels(im,'CBA'[:min(r,3)],art) if art else panels(im,'CBA'[:min(r,3)])
        except ValueError:
            self.revision=None;self.objects.pending=None
            raise
        self.prefix_vote=None
        return self.observe_tiles(solid,r,facts,other,reference,full_item,disputed)

    def observe_tiles(self,solid,r,facts,other,reference=None,full_item=False,disputed=()):
        self.rare_conflict=[];self.recovered=[];self.measured=None
        self.replaced=[];self.retained=[];self.deferred=[]
        want='CBA'[:min(r,3)]
        if not want:raise ValueError('等待确认星见雅轮次')
        try:
            solid=checked(solid)
            self.candidate=solid
            # Preserve only directly measured footprints for receipt checks.
            # Later steps may patch solid in place using prior observations.
            measured=solid.copy()
            grades={t['q'] for t in solid}
            for j,g in enumerate(want):
                if g not in grades and facts.get(8202+j)!=0:
                    raise ValueError('等待 '+g+' 级完整轮廓')
            # Preserve cells of confirmed grades, not the first guess of
            # internal seams. If a new reading covers exactly the same cells
            # with different boundaries, replace only the affected objects.
            old=self.objects.confirmed
            # A reveal highlight can blank a few complete objects. Only fill
            # a strict subset of a previously closed board with identical
            # geometry. Never use this rule to infer a newly opened grade.
            if want==self.closed and self.saved and len(solid)<len(self.saved):
                current=set(geometry(solid))
                if current < set(geometry(self.saved)):
                    missing=[p for p in self.saved if geometry([p])[0] not in current]
                    covered=sum(mask(p).bit_count() for p in self.saved)
                    gap=sum(mask(p).bit_count() for p in missing)
                    if len(missing)<=4 and gap<=.15*covered:
                        self.retained=missing
                        solid=solid+missing
            correction=retain_proven(self.saved,solid,want,facts,other)
            if correction is not None:
                solid,retained=correction
                self.retained.append(retained)
            rebuild=[];drop=set();lost=False
            for g in want:
                prior=[t for t in self.saved if t['q']==g]
                now=[t for t in solid if t['q']==g]
                if not prior:continue
                orig=sum(mask(t) for t in prior)
                updated=sum(mask(t) for t in now)
                # A highlight can fragment a confirmed rectangle when the
                # next grade opens. A missing corner is not a new rare slot.
                # Only bridge a strict subset with no contrary grade, icon,
                # category anchor or numeric clue. Keep ordinary revision
                # voting for an actual change of partition or footprint.
                if orig&updated!=orig and not updated&~orig:
                    i='CBASZ'.index(g)
                    absent=orig&~updated
                    matches=(facts.get(8202+i,len(prior))==len(prior)
                             and (not i or facts.get(8101+i,orig.bit_count())==orig.bit_count()))
                    if (matches and not any(t.get('region') for t in prior)
                        and not any(mask(t)&orig for t in solid if t['q']!=g)
                        and not any(mask(t)&absent for t in other)):
                        for p in prior:
                            foot=mask(p)
                            pieces=[t for t in now if mask(t)&foot]
                            if (len(pieces)<2 or any(mask(t)&~foot or t.get('region')
                                or t.get('c') or 'itemId' in t for t in pieces)
                                or foot&updated==foot):
                                continue
                            for piece in pieces:
                                solid.remove(piece);now.remove(piece)
                            solid.append(p);now.append(p)
                            self.retained.append(p)
                        updated=sum(mask(t) for t in now)
                if orig&updated!=orig:
                    # A transient loss is not a correction. Allow a sustained
                    # replacement only with strong overlap, not a blank board.
                    if (orig&updated).bit_count()<.8*orig.bit_count():
                        self.revision=None
                        raise ValueError('已确认的 '+g+' 级格子暂时被遮挡')
                    lost=True
                if set(geometry(prior)).issubset(geometry(now)):continue
                # A transient joined patch must not overwrite an already
                # verified partition of exactly that patch.
                for tile in list(now):
                    if not tile.get('region'):continue
                    inside=[p for p in prior if mask(p)&mask(tile)]
                    if inside and not any(p.get('region') for p in inside) and sum(mask(p) for p in inside)==mask(tile):
                        solid.remove(tile);solid.extend(inside)
                        now.remove(tile);now.extend(inside)
                keep={mask(t) for t in now}
                affected=[t for t in prior if mask(t) not in keep]
                if not affected:continue
                drop.update((g,mask(t)) for t in affected)
                rebuild.extend(affected)
            # Extras are inferred markers outside the skill's previous coverage.
            # Full-item art can be segmented into several mutually incompatible
            # coloured pieces. Quarantine only that connected component. Never
            # erase a category, S/Z marker, or a previously verified grade.
            weak=[]
            previous_cells=sum(mask(t) for t in self.saved)
            def unverified(t):
                return not t.get('c') and not t.get('region') and t.get('q') in ('A','B',None)
            solid_cells=sum(mask(s) for s in solid)
            weak_old=[t for t in old if unverified(t) and not (mask(t)&previous_cells)]
            uncertain=[t for t in other if unverified(t) and not (mask(t)&solid_cells)]
            for t in uncertain:
                for prev in weak_old:
                    if mask(t)&mask(prev) and mask(t)!=mask(prev) and t.get('w') and prev.get('w'):
                        self.ambiguous|=mask(t)|mask(prev)
            if self.ambiguous:
                flagged=[t for t in weak_old if mask(t)&self.ambiguous and not mask(t)&solid_cells]
                if flagged:
                    old=[t for t in old if t not in flagged]
                    self.objects.confirmed=old;self.confirmed=old
                    self.objects.pending=None
                self.deferred=[t for t in uncertain if mask(t)&self.ambiguous]
                other=[t for t in other if t not in self.deferred]
            for t in old:
                foot=mask(t)
                if foot&previous_cells or not unverified(t):continue
                new=next((s for s in solid if mask(s)&foot and not s.get('region')),None)
                if not new:continue
                if foot.bit_count()>1 and mask(new)&foot!=foot:continue
                if ((t['x'],t['y'])!=(new['x'],new['y']) or
                    (t.get('q') and t['q']!=new['q']) or
                    (t.get('w') and mask(new)!=foot)):
                    drop.add((t.get('q'),foot));weak.append(t)
            rebuild.extend(weak)
            # Conflicting full-grade evidence invalidates any cached quote.
            # A rare backed by a real reveal or category is never dropped.
            recover=[]
            for t in old:
                if t.get('q') not in ('S','Z'):continue
                foot=mask(t)
                if not foot&solid_cells:continue
                self.rare_conflict.append(t)
                if ((t['q'],foot) not in disputed or t.get('c') or t.get('region')
                    or not any(not s.get('region') and mask(s)&foot==foot for s in solid)
                    or any(item.get('q') in ('S','Z') and mask(item)&foot for item in other)):
                    self.revision=None
                    raise ValueError('已知稀有藏品与本轮技能不一致')
                recover.append(t)
                drop.add((t['q'],foot))
            rebuild.extend(recover)
            if rebuild:
                key=signature(solid),tuple(sorted(facts.items())),signature(recover)
                previous=getattr(self,'revision',None)
                votes=previous[1]+1 if previous and previous[0]==key else 1
                self.revision=(key,votes)
                required=4 if lost else (2 if all(t.get('region')for t in rebuild) else 3)
                if weak:required=max(required,3)
                if recover:required=max(required,4)
                if votes<required:
                    raise ValueError('正在复核新揭示的轮廓' if weak else '正在复核同色区域的分界线')
            else:self.revision=None
            blocked=free_mask(solid)
            extra=[]
            for t in other:
                area=rect(t['x'],t['y'],t.get('w',1),t.get('h',1))
                if not area&blocked:continue
                if t.get('q') in set(want) or area&blocked!=area:raise ValueError('有标记与轮廓不符')
                extra.append(t)
            if rebuild:
                candidate=StableObjects()
                candidate.confirmed=[t for t in old if (t.get('q'),mask(t)) not in drop]
                # The new partition has already passed the repeated-read check.
                revised=checked(combine(candidate.confirmed,solid))
                for j,g in enumerate('CBASZ'):
                    k=8202+j
                    group=[t for t in revised if t.get('q')==g]
                    if k in facts and g in want and not any(t.get('region')for t in group) and len(group)!=facts[k]:
                        raise ValueError('更新后件数与已知线索冲突')
                candidate.confirmed=revised
                if extra:
                    # New unrelated markers still require two reads.
                    candidate.pending=self.objects.pending
                try:merged=candidate.observe(solid+extra,want,reference,full_item)
                except ValueError:
                    self.objects.pending=candidate.pending
                    raise
                self.objects=candidate;self.revision=None;self.replaced=weak
                self.recovered=recover;self.rare_conflict=[]
            else:merged=self.objects.observe(solid+extra,want,reference,full_item)
        except ValueError as e:
            # Keep the revision votes while additional objects await their
            # second observation. Resetting here would create a permanent loop.
            if str(e) not in ('正在复核同色区域的分界线','正在复核新揭示的轮廓','正在确认新轮廓和品类'):self.revision=None
            if str(e)!='正在确认新轮廓和品类':self.objects.pending=None
            self.prev=None
            raise
        self.measured=measured+extra
        self.saved=solid;self.closed=want;self.confirmed=merged
        return self.confirmed
