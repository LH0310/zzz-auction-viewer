"""Offline catalogue matching. Descriptors only, no display assets."""
import cv2 as cv
from pathlib import Path
from profile_mode import CUSTOM_ICONS, ICON_DIR, ART
import numpy as np,json
from functools import lru_cache
P=Path(__file__).parent
NAMES=json.loads((P/'names.json').read_text(encoding='utf8'))
ITEMS=json.loads((P/'facts.json').read_text(encoding='utf8'))['items']
from icon_vectors import embedding,BG,catalog_features
@lru_cache(1)
def atlas():
    with np.load(ICON_DIR/'fingerprints.npz',allow_pickle=False) as z:
        if z['index'].tolist()!=NAMES:raise ValueError('图鉴顺序异常')
        a=z['vectors'].astype('f')
    return a
def locate(t):return tuple(t.get(k) for k in ('x','y','w','h'))
def patch(im,t,settle=False):
    x,y,w,h=locate(t)
    unit=22.85 if settle else 30
    left,top=(393,129) if settle else (118,105)
    X=left+unit*(x+w/2);Y=top+unit*(y+h/2)
    return X,Y,min(w,h)*unit

def similarities(im,t,settle=False):
    if not ART:return
    g=t.get('q')
    if g not in BG or t.get('region') or not t.get('w') or not t.get('h'):return
    x,y,size=patch(im,t,settle)
    d=round(size*.39)
    chip=im[round(y)-d:round(y)+d,round(x)-d:round(x)+d]
    if chip.shape[:2]!=(2*d,2*d):return
    mono=cv.cvtColor(chip,cv.COLOR_BGR2GRAY)
    if mono.std()<21 or int(mono.max())-int(mono.min())<99:return
    if np.count_nonzero(mono<85)<7 or np.count_nonzero(mono>145)<7:return
    tiles=[]
    for scale in (.72,.82,.91,1.0,1.10):
        side=round(size*scale)
        for dx,dy in ((0,0),(-1,0),(1,0),(0,1),(0,-1)):
            crop=cv.getRectSubPix(im,(side,side),(x-.5+dx,y-.5+dy))
            tiles.append(cv.resize(crop,(16,16),interpolation=cv.INTER_AREA))
    return (embedding(tiles)@atlas().T).max(0)

def score(im,t,settle=False):
    # Standard matches compete across the entire catalogue.
    return best_score(similarities(im,t,settle))

def best_score(scores):
    if scores is None:return
    scores=scores.copy()
    j=int(scores.argmax());best=float(scores[j]);scores[j]=-2
    gap=best-float(scores.max())
    return j,round(best,4),round(gap,4)

def identify(im,t,settle=False):
    return accept_score(t,score(im,t,settle))

def accept_score(t,r):
    if r is None:return
    j,s,margin=r
    g,c,w,h,price=ITEMS[j]
    if s<.82 or margin<(.09 if s>=.91 else .12) or (g,w,h)!=(t.get('q'),t.get('w'),t.get('h')):return
    if t.get('c') and c!=t['c']:return
    return j,s,margin

def match_framed(scores,t):
    # Only for a received full-picture reveal with independently confirmed
    # frame and grade. Similar art exists at several levels. Require agreement
    # on category across the global leaders AND a decisive winner among all
    # items compatible with the frame. Never use this for settlement labels.
    if scores is None or t.get('q') not in ('C','B','A') or t.get('region'):return
    legal=[i for i,(g,c,w,h,v) in enumerate(ITEMS) if (g,w,h)==(t['q'],t['w'],t['h'])]
    if not legal:return
    j=max(legal,key=lambda i:scores[i])
    best=float(scores[j]);cat=ITEMS[j][1]
    if best<.82 or best<float(scores.max())-.06 or t.get('c') not in (None,cat):return
    outside=max(float(scores[i]) for i,it in enumerate(ITEMS) if it[1]!=cat)
    runner=max((float(scores[i]) for i in legal if i!=j),default=0.)
    margin=best-max(runner,outside)
    if margin<.12:return
    return j,round(best,4),round(margin,4)

def confirm_picture(im,t,scores,*,received=False):
    """Cross-check a near tie using a different descriptor on the *live* pixels.

    The second projection is shared with the receipt reader. No receipt,
    future frames, totals, or historical frequencies are used here.
    """
    if scores is None or t.get('region') or not t.get('w') or not t.get('h'):return
    from manifest import feature,refs,descriptor,POOL
    eligible=POOL.get((t.get('q'),t['w'],t['h']))
    if eligible is None or not len(eligible):return
    # Only a confirmed full-picture receipt with a checked four-sided
    # frame may use the restricted matching path. A colour/outline clue
    # or price tag alone cannot authorize a near match.
    j=int(eligible[scores[eligible].argmax()]) if received else int(scores.argmax())
    q,c,w,h,_=ITEMS[j]
    if (q,w,h)!=(t.get('q'),t['w'],t['h']) or t.get('c') not in (None,c):return
    if scores[j]<(.74 if received else .84):return
    alt=eligible[eligible!=j]
    if scores[j]-scores[alt].max(initial=0)<.035:return
    if received:
        if scores[j]<scores.max()-.06:return
        if scores[j]-max(float(scores[k]) for k,a in enumerate(ITEMS) if a[1]!=c)<.10:return
    crop=cv.resize(im[105:405,118:478],(276,230),interpolation=cv.INTER_CUBIC)
    other=(feature(list(descriptor(crop,*locate(t))))@refs().T).max(0)
    if int(other.argmax())!=j or other[j]<(.76 if received else .84):return
    diff=float(other[j]-other[alt].max(initial=0))
    if diff<.12 or other[j]-max(float(other[k]) for k,a in enumerate(ITEMS) if a[1]!=c)<.12:return
    if received and min(float(scores[j]),float(other[j]))<.84:
        # Stronger separation among genuinely competing items compensates
        # for a smaller or dimmer icon. Never infer an ID from a price tie.
        if scores[j]-scores[alt].max(initial=0)<.12:return
    return j,round(float(min(scores[j],other[j])),4),round(diff,4)

def pose_features(tiles):
    from manifest import feature
    h,w=tiles.shape[1:3]
    d=round(.4*min(h,w))
    chips=[cv.resize(pic[h//2-d:h//2+d,w//2-d:w//2+d],(16,16),
                     interpolation=cv.INTER_AREA) for pic in tiles]
    return embedding(chips),feature(chips)


@lru_cache(1)
def pose_bank():
    with np.load(ICON_DIR/'z_poses.npz',allow_pickle=False) as z:
        ids=np.array([NAMES.index(name) for name in z['names']])
        return ids,z['first'].astype('f'),z['second'].astype('f')


@lru_cache(1)
def pose_shapes():
    if not ART:return frozenset()
    return frozenset(tuple(ITEMS[j][2:4]) for j in catalog_bank()[0])


@lru_cache(2)
def catalog_bank(grade='Z'):
    with np.load(ICON_DIR/('s_catalog.npz' if grade=='S' else 'z_catalog.npz'),allow_pickle=False) as z:
        ids=z['ids']
        if z['names'].tolist()!=[NAMES[i] for i in ids]:raise ValueError(grade+' 图鉴序号异常')
        if set(ids)!={i for i,row in enumerate(ITEMS) if row[0]==grade}:
            raise ValueError(grade+' 图鉴不完整')
        return ids,z['first'].astype('f'),z['second'].astype('f')


@lru_cache(2)
def catalog_peers(grade='Z'):
    ids=catalog_bank(grade)[0]
    return {j:(ids!=j)&np.array([ITEMS[k][2:4]==ITEMS[j][2:4] for k in ids])
            for j in set(ids)}


def catalog_score(tile,grade='Z'):
    # Probe scale and alignment at the original resolution. Both encoders
    # must agree on the same crop and the same reference pose.
    h,w=tile.shape[:2]
    chips=[]
    for scale in (.76,.81,.86):
        side=round(min(h,w)*scale)
        for dx,dy in ((0,0),(0,1),(0,-1),(1,0),(-1,0)):
            crop=cv.getRectSubPix(tile,(side,side),(w/2-.5+dx,h/2-.5+dy))
            chips.append(cv.resize(crop,(16,16),interpolation=cv.INTER_AREA))
    # Small icons sit slightly below the mathematical cell centre. A
    # half-pixel shift at this resolution can hide the distinguishing mark.
    if grade=='S' and min(w,h)==30:
        for dx in (-.5,0,.5,1.):
            for dy in (.5,1.,1.5,2.):
                crop=cv.getRectSubPix(tile,(24,24),(w/2-.5+dx,h/2-.5+dy))
                chips.append(cv.resize(crop,(16,16),interpolation=cv.INTER_AREA))
    a,b=catalog_features(chips)
    ids,first,second=catalog_bank(grade)
    sim=np.minimum(a@first.T,b@second.T).max(0)
    i=int(sim.argmax())
    j=int(ids[i])
    gap=sim[i]-sim[ids!=j].max()
    peer_gap=sim[i]-sim[catalog_peers(grade)[j]].max(initial=0)
    return j,float(sim[i]),float(gap),float(peer_gap)


def catalog_pose(tile,t,*,settlement_leader=None):
    if np.ptp(tile,axis=(0,1)).max()<80:return
    j,s,gap,peer_gap=catalog_score(tile,t['q'])
    q,c,w,h,_=ITEMS[j]
    if (q,w,h)!=(t.get('q'),t.get('w'),t.get('h')) or t.get('c') not in (None,c):return
    # Almost identical icons may be distinguished by the observed footprint.
    # Still require an outright global winner; never promote a runner-up.
    # On tiny receipt icons the static reader can independently agree
    # with the pose winner. Require separation within the actual footprint.
    if (q=='S' and j==settlement_leader and s>=.95 and gap>=.02 and peer_gap>=.09):
        return j,round(s,4),round(gap,4)
    if (s>=.86 and gap>=.10 or s>=.92 and gap>=.03 and peer_gap>=.045
            or q=='S' and s>=.95 and gap>=.015 and peer_gap>=.12):
        return j,round(s,4),round(gap,4)


def live_pose(im,t):
    """A confirmed live frame and full-picture receipt are required by scan.
    Test both projections on the same pose. Compare all catalogue entries,
    including lookalikes of other sizes. Do not use at settlement.
    """
    if t.get('q') not in ('Z','S') or t.get('dashed') or t.get('region'):return
    from manifest import refs
    x,y,w,h=locate(t)
    if t['q']=='Z' and (w,h) not in pose_shapes():return
    tile=im[105+30*y:105+30*(y+h),118+30*x:118+30*(x+w)]
    if tile.shape!=(30*h,30*w,3):return
    if CUSTOM_ICONS or t['q']=='S':return catalog_pose(tile,t)
    ids,first,second=pose_bank()
    if (w,h) not in {tuple(ITEMS[i][2:4]) for i in ids}:return catalog_pose(tile,t)
    a,b=pose_features(tile[None])
    sim=np.minimum(first@a[0],second@b[0])
    i=int(sim.argmax())
    j=int(ids[i])
    q,c,u,v,_=ITEMS[j]
    if sim[i]<.86:return catalog_pose(tile,t)
    if (q,u,v)!=('Z',w,h) or t.get('c') not in (None,c):return
    rivals=np.maximum(atlas()@a[0],refs()@b[0])
    rivals[j]=-1
    gap=float(sim[i]-max(rivals.max(),sim[ids!=j].max(initial=0)))
    if gap<.14:return
    return j,round(float(sim[i]),4),round(gap,4)


def animated_picture(im,t,scores):
    """Only after a full reveal and a separately confirmed Z frame/category.

    Animation can change the silhouette even after the flash. Require two
    catalogue projections to agree globally and separate all shape peers.
    The normal three-frame vote still runs before any ID reaches pricing.
    """
    if scores is None or t.get('q')!='Z' or not t.get('c'):return
    from manifest import POOL,feature,refs
    x,y,w,h=locate(t)
    legal=POOL.get(('Z',w,h))
    j=int(scores.argmax())
    if legal is None or j not in legal or ITEMS[j][1]!=t['c']:return
    other=legal[legal!=j]
    gap=float(scores[j]-scores[other].max(initial=0))
    if scores[j]<.70 or gap<.17 or scores[j]-np.partition(scores,-2)[-2]<.07:return
    # Keep the native board resolution. A second resize to settlement
    # scale blurs the moving artwork and can swap close global leaders.
    cx,cy,side=patch(im,t)
    chips=[cv.resize(cv.getRectSubPix(im,(size,size),(cx-.5+dx,cy-.5+dy)),(16,16),
                     interpolation=cv.INTER_AREA)
           for size in range(round(.73*side),round(1.07*side)+1,2)
           for dx in (-1,0,1) for dy in (-1,0,1)]
    alt=(feature(chips)@refs().T).max(0)
    margin=float(alt[j]-alt[other].max(initial=0))
    if alt[j]<.61 or margin<.16 or alt[j]-np.partition(alt,-2)[-2]<.008 or int(alt.argmax())!=j:return
    return j,round(float(min(scores[j],alt[j])),4),round(min(gap,margin),4)

def small_picture(im,t,*,verified_pair=False):
    """Two projections of a small icon on an already verified footprint."""
    from manifest import feature,refs,POOL
    x,y,w,h=locate(t)
    if min(w,h)!=1 or t.get('region') or t.get('dashed'):return
    legal=POOL.get((t.get('q'),w,h))
    if legal is None or not len(legal):return
    grid=im[105:405,118:478]
    cx=30*x+15*w;cy=30*y+15*h
    chip=grid[cy-12:cy+12,cx-12:cx+12]
    if chip.shape!=(24,24,3) or np.ptp(chip,axis=(0,1)).max()<125:return
    # A plain category glyph has very few distinct colour bins.
    if len(np.unique((chip//32).astype(np.int16)@np.array([64,8,1],np.int16)))<16:return
    crops=[cv.resize(cv.getRectSubPix(grid,(size,size),(cx-.5+i,cy-.5+j)),(16,16),
                     interpolation=cv.INTER_AREA)
           for size in range(20,37,2) for i in (-1,0,1) for j in (-1,0,1)]
    results=[]
    for encode,templates in ((embedding,atlas),(feature,refs)):
        scores=(encode(crops)@templates().T).max(0)
        j=int(legal[scores[legal].argmax()])
        cat=ITEMS[j][1]
        if t.get('c') not in (None,cat):return
        pair=verified_pair and w*h==2
        if scores[j]<scores.max()-(.035 if pair and t['q']=='C' else .00001):return
        gap=float(scores[j]-scores[legal[legal!=j]].max(initial=0))
        outside=max(float(scores[i]) for i,row in enumerate(ITEMS) if row[1]!=cat)
        if scores[j]-outside<(.05 if pair and t['q']=='C' else .10 if pair and t['q']=='Z' else .16):return
        results.append((j,float(scores[j]),gap))
    if results[0][0]!=results[1][0]:return
    low=min(v for _,v,_ in results)
    margin=min(d for _,_,d in results)
    if pair and t['q']=='Z' and low>=.65 and margin>=.17:
        return results[0][0],round(low,4),round(margin,4)
    if pair and t['q']=='C' and low>=.72 and margin>=.09 and max(r[2] for r in results)>=.18:
        return results[0][0],round(low,4),round(margin,4)
    if not (low>=.85 and margin>=.05 or low>=.69 and margin>=.18
            and max(v for _,v,_ in results)>=.75):return
    return results[0][0],round(low,4),round(margin,4)


class Identity:
    def __init__(self):
        self.pending={};self.locked={};self.last=None;self.disputed=set();self.art=[];self.boxes=[];self.votes={}
        self.picture_until=-1.
        self.last_pixels={}
    def due(self,now,retry):
        # A useful pose may last only two frames. After a qualifying vote
        # briefly resample faster, without speeding up ordinary scanning.
        recent=any(self.votes.get(k) and 0<=now-self.votes[k][-1][1]<2.8 for k in retry)
        return self.last is None or now-self.last>=(.08 if recent else .135)
    def read(self,im,tiles,now,settle=False,framed=(),small=(),extra=(),retry=(),reuse=False):
        if not ART or im is None or not tiles:return
        if not self.due(now,retry):return
        self.last=now
        current={}
        pixels={}
        self.votes={k:v for k,v in self.votes.items() if v and 0<=now-v[-1][1]<(1.25 if settle else 2.8)}
        for t in tiles:
            if t.get('region') or not t.get('q') or not t.get('w'):continue
            k=locate(t)
            if k in self.disputed:continue
            # A framed retry needs the full, unmodified vector. Reuse it
            # only for identical pixels (all 25 samples, including borders).
            result=None
            if k not in extra and not settle and (reuse or (k,t.get('q')) in framed):
                x,y,size=patch(im,t)
                radius=int(np.ceil(size*.55))+4
                crop=im[max(0,int(y)-radius):int(y)+radius+1,max(0,int(x)-radius):int(x)+radius+1]
                token=(t['q'],im.shape,crop.tobytes())
                prior=self.last_pixels.get(k)
                scores=prior[1] if prior and prior[0]==token else similarities(im,t)
                pixels[k]=(token,scores)
                result=accept_score(t,best_score(scores))
                if (k,t.get('q')) in framed:
                    result=result or match_framed(scores,t) or confirm_picture(im,t,scores,received=True)
                    if (result is None and k in retry and k not in self.locked
                            and (retry[k][0] if isinstance(retry[k],tuple) else 'Z')==t['q']):
                        result=live_pose(im,t) or animated_picture(im,t,scores)
            elif k not in extra:
                result=identify(im,t,settle)
            if result is None and k in small and k not in self.locked:
                result=small_picture(im,t,verified_pair=k not in extra and (k,t.get("q")) in framed)
            if result is None:
                old=self.votes.get(k)
                if old:
                    g,c,*_=ITEMS[old[-1][0]]
                    if t['q']!=g or t.get('c') and t['c']!=c:self.votes.pop(k,None)
                continue
            j,s,margin=result
            prior=self.votes.get(k,())
            if prior and prior[-1][0]!=j:prior=()
            window=[(i,tick)for i,tick in prior if 0<=now-tick<(1.25 if settle else 2.8) and i==j]
            window.append((j,now))
            self.votes[k]=window[-3:]
            repeats=len(window)
            current[k]=(j,repeats,now)
            if repeats>=3:
                if k in self.locked and self.locked[k][0]!=j:
                    self.disputed.add(k);del self.locked[k]
                else:self.locked.setdefault(k,(j,s,margin))
        self.last_pixels=pixels
        self.pending=current
    def scan(self,im,now,confirmed=(),*,received=False,retry=()):
        if received:
            self.picture_until=now+3.0
        if not self.due(now,retry):return self.art
        # Frames can validate the rim independently of any catalogue image.
        if not ART:
            self.last=now
            self.boxes=artwork_boxes(im)
            return []
        ts=artwork_boxes(im);self.boxes=ts
        framed=set()
        small=set();extra=set()
        if received and confirmed:
            from recognition.overlays import rim_ok
            hsv=cv.cvtColor(im[105:405,118:478],cv.COLOR_BGR2HSV)
            detected={locate(t):t for t in ts}
            ts=list(ts)
            for t in confirmed:
                if not t.get('w') or not t.get('h') or not t.get('q') or t.get('region'):continue
                k=locate(t)
                if min(k[2:])!=1 or k in self.locked or k in self.disputed or t.get('dashed'):continue
                component=detected.get(k)
                if component is not None and component['q']!=t['q']:continue
                if not rim_ok(hsv,t,component is None,True,True,picture=True):continue
                small.add(k)
                if component is None:
                    ts.append(dict(t));extra.add(k)
        if not ts:
            self.pending={};self.art=[];self.last=now
            return []
        if confirmed or 0<=self.picture_until-now<=3.0:
            from recognition.overlays import rim_ok
            hsv=cv.cvtColor(im[105:405,118:478],cv.COLOR_BGR2HSV)
            for t in ts:
                k=locate(t)
                known=next((p for p in confirmed if locate(p)==k and not p.get('region')),None)
                if known is not None:
                    if known.get('q') not in (None,t['q']):continue
                    if known.get('c'):t['c']=known['c']
                if (known is not None or 0<=self.picture_until-now<=3.0) and rim_ok(hsv,t,True,True,True,picture=True):
                    framed.add((k,t['q']))
        if retry:
            from recognition.overlays import rim_ok
            hsv=cv.cvtColor(im[105:405,118:478],cv.COLOR_BGR2HSV)
            for t in ts:
                k=locate(t)
                if k not in retry or k in self.locked:continue
                # Legacy retry entries are Z-only. Never transfer a receipt
                # across a conflicting grade at the same coordinates.
                grade,cat=retry[k] if isinstance(retry[k],tuple) else ('Z',retry[k])
                if t['q']!=grade or t.get('c') and t['c']!=cat:continue
                if rim_ok(hsv,t,True,True,True,picture=True):
                    t['c']=cat
                    framed.add((k,grade))
        self.read(im,ts,now,framed=framed,small=small,extra=extra,retry=retry,reuse=True)
        self.art=[dict(x=t['x'],y=t['y'],w=t['w'],h=t['h'],q=t['q'],c=t['c'])
                  for t in self.apply(ts)[1] if locate(t) in self.pending and self.pending[locate(t)][0]==t['itemId']]
        return self.art
    def apply(self,tiles):
        out=[];details=[]
        for t in tiles:
            hit=self.locked.get(locate(t))
            if hit and not t.get('region'):
                j,s,margin=hit;g,c,w,h,v=ITEMS[j]
                if t.get('q')==g and (not t.get('c') or t['c']==c):
                    t=dict(t,c=c,itemId=j)
                    details.append(dict(t,name=NAMES[j],price=v,similarity=s,margin=margin))
            out.append(t)
        return out,details

def artwork_boxes(im):
    """Read the frame of a detailed picture, not the colours of the artwork.
    Dashed markers, text and grey category glyphs must not define shapes."""
    crop=im[105:405,118:478]
    if crop.shape!=(300,360,3):return []
    lum=cv.cvtColor(crop,cv.COLOR_BGR2GRAY)
    field=cv.cvtColor(crop,cv.COLOR_BGR2HSV)
    contours,_=cv.findContours((lum>52).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for outline in contours:
        a,b,sw,sh=cv.boundingRect(outline)
        x,y,w,h=(round(k/30) for k in (a,b,sw,sh))
        if (not 1<=w<=4 or not 1<=h<=4 or w*h>12 or x+w>12 or y+h>10
            or abs(30*x+2-a)>2 or abs(30*y+2-b)>2 or abs(sw+2-30*w)>3 or abs(sh+2-30*h)>3
            or cv.contourArea(outline)<.84*sw*sh):continue
        zone=lum[b+3:b+sh-3,a+3:a+sw-3]
        if not zone.size or zone.max()<145 or zone.min()>=85:continue
        rim=field[b+1:b+sh-1,a+1:a+sw-1]
        samples=np.vstack([rim[1],rim[-2],rim[:,1],rim[:,-2]])
        H,Sat,V=samples.T
        active=(Sat>53)&(V>=55)
        if active.mean()<.60:continue
        for g,lo,hi in [('C',62,89),('B',91,120),('A',124,152),('S',14,33),('Z',0,9)]:
            if (active&(H>=lo)&(H<=hi)).mean()>=.55:
                boxes.append(dict(q=g,x=x,y=y,w=w,h=h))
                break
    return boxes

def merge_art(tiles,art):
    if not art:return tiles
    from grid_geometry import rect
    out=list(tiles)
    for t in art:
        area=rect(*locate(t))
        rest=[]
        for item in out:
            m=rect(item['x'],item['y'],item.get('w',1),item.get('h',1))
            if not area&m:rest.append(item);continue
            if (not item.get('w') or item.get('dashed')) and (item['x'],item['y'])!=(t['x'],t['y']):break
            if area&m!=m or (item.get('c') and t.get('c') and item['c']!=t['c']):break
            if item.get('q') in ('S','Z') and item.get('q')!=t.get('q') and not t.get('c'):break
            if item.get('c') and not t.get('c'):
                if m!=area:break
                t=dict(t,c=item['c'])
            if m==area and item.get('q') and item['q']!=t['q']:break
        else:out=rest+[t]
    return out

def reconcile_prior(prior,confirmed):
    """Repair colour fragments within a triple-checked icon only.
    Do not replace crossing outlines or incompatible category observations.
    Existing locked items always require exactly the same footprint."""
    if not confirmed or not prior:return prior
    from recognition.evidence import mask
    art=[]
    for t in confirmed:
        area=mask(t)
        inside=[v for v in prior if mask(v)&area]
        if inside and all(mask(v)&area==mask(v) and
                          (not v.get('c') or v.get('c')==t.get('c')) for v in inside):
            art.append(t)
    return merge_art(prior,art)


# Keep expensive subpixel searches off the screen reader. One outstanding
# job per match, with no shared mutable reader state on the worker.
@lru_cache(1)
def picture_worker():
    from concurrent.futures import ThreadPoolExecutor
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="picture-check")


def detailed_icon(grid, t):
    if not ART:return
    from manifest import feature, refs
    x, y, w, h = locate(t)
    cx, cy = x*30+w*15, y*30+h*15
    chip = grid[cy-12:cy+12, cx-12:cx+12]
    if chip.shape != (24, 24, 3) or np.ptp(chip, axis=(0, 1)).max() < 110:
        return
    if len(np.unique((chip//32).astype(np.int16) @ np.array([64,8,1],np.int16))) < 16:
        return
    # Small icons do not necessarily sit on integer pixel centres.
    crops = [cv.resize(cv.getRectSubPix(grid,(s,s),(cx-.5+i,cy-.5+j)),
                       (16,16),interpolation=cv.INTER_AREA)
             for s in range(19,38) for i in np.arange(-2,2.1,.5)
             for j in np.arange(-2,2.1,.5)]
    scores = []
    offsets = []
    for encode, templates in ((embedding,atlas),(feature,refs)):
        matrix = encode(crops) @ templates().T
        row = matrix.max(0)
        scores.append(row)
        offsets.append(matrix[:,row.argmax()].argmax())
        del matrix
    votes = [best_score(row) for row in scores]
    j = votes[0][0]
    if votes[1][0] != j:
        return
    grade, cat, width, height, _ = ITEMS[j]
    if (grade,width,height) != (t['q'],w,h) or t.get('c') not in (None,cat):
        return
    low = min(v[1] for v in votes)
    gap = min(v[2] for v in votes)
    if low >= .70 and max(v[1] for v in votes) >= .75 and gap >= .16:
        return j,low,gap
    # A small A/B pair can share a badge with another catalogue entry.
    # Keep the global competition and require both independent projections
    # to agree even on the exact subpixel centre and scale of the artwork.
    if (grade in ("A","B") and w*h == 2 and offsets[0] == offsets[1]
            and low >= .84 and max(v[1] for v in votes) >= .90 and gap >= .12):
        return j,low,gap
    # Animated C badges sometimes resemble higher grades. Only accept an
    # exact pose match across both projections with a large margin over
    # every other legal candidate. The reviewer still needs three frames.
    if (grade == "C" and w == h == 1 and offsets[0] == offsets[1]
            and low >= .82 and max(v[1] for v in votes) >= .85 and gap >= .11):
        peers = [i for i,row in enumerate(ITEMS) if i != j and row[0] == grade
                 and tuple(row[2:4]) == (w,h)]
        if peers and all(row[j] - row[peers].max() >= .30 for row in scores):
            return j,low,gap
    from recognition.pictures import paired_pose
    return paired_pose(grid[y*30:(y+h)*30,x*30:(x+w)*30],t,j,scores)


from recognition.pictures import inspect_pictures, PictureReview
