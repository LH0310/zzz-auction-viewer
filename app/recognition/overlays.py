"""Independent outer frame evidence and short-lived flash votes."""
from collections import deque
import cv2 as cv
import numpy as np
from recognition.evidence import mask,bounds
from item_fingerprint import locate,ITEMS,score

BANDS={'C':(57,88),'B':(95,120),'A':(126,151)}
PICTURE_BANDS={**BANDS,'S':(14,33),'Z':(0,9)}

def rim_ok(hsv,t,need_pattern,component=False,highlight=False,*,picture=False):
    q=t.get('q')
    bands=PICTURE_BANDS if picture else BANDS
    if q not in bands or not t.get('w') or not t.get('h') or t.get('region'):return False
    x,y,w,h=locate(t)
    if not bounds(q,None,w,h):return False
    z=hsv[y*30:(y+h)*30,x*30:(x+w)*30]
    if z.shape[:2]!=(h*30,w*30):return False
    if need_pattern:
        core=z[6:-6,6:-6,2]
        if core.min()>68 and not (component and highlight):return False
        if core.max()<158 or np.count_nonzero(core>153)<15:return False
    lo,hi=bands[q]
    hue,sat,val=cv.split(z)
    correct=(hue>=lo)&(hue<=hi)&(sat>=54)&(val>=52)
    # All four sides, not the centre of the picture or colour of a glyph.
    for a in (correct,correct[::-1],correct.T,correct.T[::-1]):
        if a[2:6,4:-4].mean()<(.43 if component else .56):return False
    if not component and need_pattern:
        # A sub-rectangle entirely inside the picture may have a plausible
        # colour on every side. Require a real separator at its boundaries.
        for plane in (val,val.T):
            if np.mean(plane[:2,3:-3].min(0)<52)<.60:return False
    if need_pattern:
        # A proposed frame covering two independent items has a dark
        # internal gutter extending all the way across the tile.
        for grid in (val,val.T):
            for k in range(30,len(grid),30):
                stripe=grid[k-2:k+2,4:-4]
                if (stripe<48).mean(1).max()>.77:return False
    return True

class Frames:
    """Keep a confirmed outer outline separate from an exact item ID."""
    def __init__(self):
        self.window=deque(maxlen=6)
        self.last=-1.;self.frames=[];self.trusted={}
    def update(self,im,marks,identity,art,now,detailed=False):
        if 0<=now-self.last<.12:return self.frames
        self.last=now
        candidates={locate(t):t for t in marks if t.get('w') and t.get('q') in BANDS}
        components={locate(t):t for t in getattr(identity,'boxes',[])}
        candidates.update(self.trusted)
        candidates.update(components)
        for k,(j,_,_) in identity.locked.items():
            q,c,*_=ITEMS[j]
            if q in BANDS:candidates[k]=dict(zip(('x','y','w','h'),k),q=q,c=c)
        hsv=cv.cvtColor(im[105:405,118:478],cv.COLOR_BGR2HSV)
        fresh={locate(t):t for t in art}
        votes={}
        for k,t in candidates.items():
            if k in fresh or k in identity.disputed:continue
            if t.get('q') not in BANDS:continue
            # A received full-picture card may brighten the entire interior.
            # Never infer an outline from a loose marker or a card for sale.
            seen=k in components and components[k]['q']==t['q']
            prior=k in self.trusted and self.trusted[k]['q']==t['q']
            lit=seen and (detailed or prior)
            if k[2]*k[3]==1 and k not in identity.locked and not lit:
                if k not in components:continue
                best=score(im,t)
                if not best or best[1]<.64 or ITEMS[best[0]][0]!=t['q'] or ITEMS[best[0]][2:4]!=[1,1]:continue
            if rim_ok(hsv,t,k not in identity.locked,seen,lit):
                votes[k]=t['q']
        self.window.append((now,votes))
        for k in sorted(votes,key=lambda k:(k in identity.locked,k in components,k[2]*k[3]),reverse=True):
            g=votes[k]
            t=candidates[k]
            if k not in identity.locked:
                # A connected outer frame and its independent four-side
                # check still need the ordinary second Progressive reading.
                if k not in components and sum(row.get(k)==g for tick,row in self.window if 0<=now-tick<1.1)<3:continue
                t={a:t[a] for a in ('x','y','w','h','q')}
            fresh[k]=t
        # A conflicting mark outside the footprint must never be concealed.
        # A three-frame ID match and an intact outline are stronger evidence
        # than a tiny gold patch inside the artwork. Confirmed contradictory
        # rares still go through Progressive's cross-check.
        frames=list(art)
        for k,t in fresh.items():
            if t in art:continue
            bits=mask(t)
            if any(mask(p)&bits and (mask(p)&bits!=mask(p)
                   or (p.get('q') in ('S','Z') and p.get('q')!=t['q'])
                   or (p.get('q') and p['q']!=t['q'] and mask(p)==bits and
                       (k not in components or components[k]['q']!=t['q'] or p.get('c') or p.get('region')))
                   or (p.get('c') and t.get('c') and t['c']!=p['c']))
                   for p in marks):continue
            if any(mask(p)&bits for p in frames):continue
            frames.append(t)
        self.frames=frames
        self.trusted={locate(t):t for t in frames if t.get('q') in BANDS}
        return frames

def picture_marks(marks,art,components):
    # Both the connected outer component and its independent four-side
    # check must agree. Suppress only unlabelled interior colour noise.
    # A dashed category, crossing rectangle, region or rare is never erased.
    seen={(locate(t),t.get('q')) for t in components}
    backed=[mask(t) for t in art if t.get('q') in BANDS and (locate(t),t['q']) in seen]
    if not backed:return marks
    return [p for p in marks if p.get('c') or p.get('region') or 'itemId' in p
            or p.get('q') not in BANDS or not any(mask(p)&bits==mask(p) for bits in backed)]

# Historical import name used by replay clients.
from .state import BoardState as FlashVotes

def inner_glyphs(marks,art):
    result=list(marks)
    for t in art:
        if t.get('q') not in BANDS or t['w']*t['h']<3:continue
        area=mask(t)
        inside=[p for p in result if mask(p)&area]
        if len(inside)!=1:continue
        p=inside[0]
        if not p.get('w') or p.get('dashed'):continue
        if not p.get('c') or p.get('q') in ('S','Z') or mask(p).bit_count()!=1:continue
        if t.get('c') and t['c']!=p['c']:continue
        if not bounds(t['q'],p['c'],t['w'],t['h']):continue
        if 2*p['x']+1!=2*t['x']+t['w'] or 2*p['y']+1!=2*t['y']+t['h']:continue
        result[result.index(p)]=dict(t,c=p['c'])
    return result

def opening_badge(grid):
    # The transient player badge crosses the first grid seam. Until its
    # dark backing lifts we cannot tell whether the top-left item spans it.
    a=grid[:24,:42]
    b,g,r=cv.split(a)
    red=(r>180)&(g<115)&(b<90)
    return (np.count_nonzero(red[:,19:37])>=35 and red[:,29:31].any()
            and (a[:8,:35].max(2)<64).mean()>.85)

def picker_open(grid):
    """The picker replaces most of the grid, including its lower toolbar.

    Detect the spanning panel chrome, not the colour or identity of a sticker.
    Covers both the loading and populated picker. A speech bubble cannot
    occupy the scrollbar and bottom toolbar at the same time.
    """
    if grid.shape != (300,360,3):
        return False
    rail = grid[91:255,348:360]
    if (rail.max(2)<9).mean() < .20:
        return False
    footer = grid[263:273].max(2)
    if (footer<10).mean(1).max() < .70:
        return False
    bar = grid[274:, :].min(2)
    return np.count_nonzero(bar>160)>120 or (grid[88:251:5,:340:5].std()<8
                                              and grid[88:251:5,:340:5].mean()>24)

class StickerGuard:
    """Skip re-segmenting a previously confirmed, otherwise unchanged grid.
    No prices, fees, OCR images or suggested actions are stored here.
    """
    def __init__(self):
        self.key=None
        self.reference=None
        self.covered=False

    def unchanged(self,grid,key):
        if self.key!=key:
            self.reference=None
            self.key=key
        self.covered=False
        # White speech-bubble edges enter from a player portrait, span a
        # grid seam, and are much smaller than the sticker selection panel.
        if not np.any(grid[:,:2].min(2)>210):return False
        bright=(grid[:,:60].min(2)>210).astype(np.uint8)
        _,_,stats,_=cv.connectedComponentsWithStats(bright)
        boxes=[]
        for x,y,w,h,n in stats[1:]:
            if x<=1 and 20<=w<=48 and 30<=h<=52 and n>=.20*w*h:
                boxes.append((max(0,y-3),y+h+3,x+w+3))
        if not boxes:return False
        self.covered=True
        if self.reference is None or len(boxes)>3:return False
        changed=cv.absdiff(grid,self.reference)
        for y,b,right in boxes:changed[y:b,:right]=0
        # No fuzzy tolerances here: a changed mark anywhere else must
        # immediately return to recognition. No desktop pixels retained.
        return not changed.any()

    def remember(self, grid, verified):
        self.reference = grid.copy() if verified and not self.covered else None


class OutlinePulse:
    """Bridge both slopes of a received outline-and-category pulse.

    Reference pixels come from a confirmed observation. A dim frame never
    refreshes that reference, votes for an item or keeps an action alive.
    """

    def __init__(self):
        self.ref = None

    def dim(self, grid, key, now):
        if self.ref is None:
            return False
        if self.key != key or not 0 <= now - self.at <= 1.15:
            self.ref = None
            return False
        # Every edit off the affected rectangles requires a real scan.
        # Alternate highlights may rise or fall. Local edits, mixed signs,
        # new borders and new glyphs must not be hidden by this fast path.
        if cv.norm(grid, self.ref, cv.NORM_INF, self.outside) > 4:
            self.ref = None
            return False
        up,down=cv.subtract(grid,self.ref),cv.subtract(self.ref,grid)
        brighter=up.max()>4
        if brighter and down.max()>4:
            self.ref=None
            return False
        change = up if brighter else down
        if sum(cv.mean(change, mask=self.inside)[:3]) < 18:
            return False
        for y, x in self.boxes:
            a, b = self.ref[y, x], grid[y, x]
            # A blank, fresh overlay, missing icon or a changed geometry is
            # not a blink. Require a similar image at the original position.
            if (min(int(a.max()),int(b.max())) < .55*max(int(a.max()),int(b.max()))
                    or cv.matchTemplate(b,a,cv.TM_CCOEFF_NORMED)[0,0] < (.88 if brighter else .69)
                    or (brighter and (change[y,x].max(2)>4).mean()<.4)):
                self.ref = None
                return False
        return True

    def remember(self, grid, key, now, items):
        self.ref = None
        if not items:
            return
        inside = np.zeros(grid.shape[:2], np.uint8)
        self.boxes = []
        for item in items:
            if (
                not item.get("w")
                or not item.get("h")
                or not item.get("c")
                or item.get("region")
                or item.get("dashed")
            ):
                return
            i, j, w, h = locate(item)
            y, x = slice(j * 30, (j + h) * 30), slice(i * 30, (i + w) * 30)
            inside[y, x] = 1
            self.boxes.append((y, x))
        self.inside = cv.dilate(inside, np.ones((5, 5), np.uint8))
        self.outside = 1 - self.inside
        self.key = key
        self.at = now
        self.ref = grid.copy()
