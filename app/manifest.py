"""Read the entire settlement rectangle independently of the preview."""
import cv2 as cv,numpy as np
from functools import lru_cache
from item_fingerprint import ITEMS,NAMES,BG
from grid_geometry import rect
from profile_mode import ART, ICON_DIR
import time
SHAPES=sorted(set(tuple(i[2:4]) for i in ITEMS))
GRADES='CBASZ'
POOL={(g,w,h):np.array([i for i,(q,c,x,y,v) in enumerate(ITEMS) if (g,w,h)==(q,x,y)],int)
      for g in GRADES for w,h in SHAPES}
from icon_vectors import feature
@lru_cache(1)
def refs():
    with np.load(ICON_DIR/'items23.npz',allow_pickle=False) as f:
        if f['names'].tolist()!=NAMES:raise ValueError('目录版本不匹配')
        return f['vec'].astype('f')
def edge(p):
    # p ... x 8 ; relative valley depth across grid boundaries
    s=p.mean(-2)
    low=np.min(s[...,2:6],axis=-1)
    side=np.minimum(s[...,:2].mean(-1),s[...,6:].mean(-1))
    return np.clip((.80-low/np.maximum(1.,side))/.115,-2.2,2.2)
def colour(p):
    h,s,v=p.T
    ok=(s>46)&(v>48)
    hits=[np.mean(ok&(h>=lo)&(h<=hi)) for lo,hi in [(60,90),(91,120),(123,153),(13,33),(0,9)]]
    return GRADES[np.argmax(hits)],max(hits)
def descriptor(pic,x,y,w,h):
    loc=(((x+w*.5)*23)-.5,((y+h*.5)*23)-.5)
    n=23*min(w,h)
    for sc in (.78,.87,.96,1.05):
        side=round(sc*n)
        for dx,dy in ((0,0),(1,0),(-1,0),(0,1),(0,-1)):
            yield cv.resize(cv.getRectSubPix(pic,(side,side),(loc[0]+dx,loc[1]+dy)),(16,16),interpolation=cv.INTER_AREA)
def dark_centres(pic,large,hsv,active):
    """Restore enclosed dark cells only as part of a verified catalogue pose.

    A hole may be a true vacancy. Never fill a cell independently or use
    the receipt value as evidence of which icon should cover it.
    """
    from item_fingerprint import catalog_pose
    hits={}
    for y0,x0 in zip(*np.where(~active[1:-1,1:-1])):
        cx,cy=int(x0)+1,int(y0)+1
        if active[cy-1:cy+2,cx-1:cx+2].sum()!=8:
            continue
        for w,d in SHAPES:
            if min(w,d)<3:
                continue
            for y in range(max(0,cy-d+2),min(cy,11-d)):
                for x in range(max(0,cx-w+2),min(cx,13-w)):
                    if active[y:y+d,x:x+w].sum()!=w*d-1:
                        continue
                    a=hsv[y*23+2:(y+d)*23-2,x*23+2:(x+w)*23-2]
                    grade,coverage=colour(np.vstack((a[:2].reshape(-1,3),a[-2:].reshape(-1,3),
                                                     a[:,:2].reshape(-1,3),a[:,-2:].reshape(-1,3))))
                    if grade not in ("S","Z") or coverage<.80:
                        continue
                    tile=large[30*y:30*(y+d),30*x:30*(x+w)]
                    hit=catalog_pose(tile,dict(q=grade,w=w,h=d))
                    if not hit or hit[1]<.88 or hit[2]<.12:
                        continue
                    scores=(feature(list(descriptor(pic,x,y,w,d)))@refs().T).max(0)
                    if scores.argmax()==hit[0] and scores[hit[0]]>=.82:
                        hits[rect(x,y,w,d)]=1<<(12*cy+cx)
    return hits


def extract(pic, *, poses=False):
    if not ART:return []
    # Revisit the original pixels, not the already downsampled receipt.
    if poses:
        from item_fingerprint import catalog_pose
        large=cv.resize(pic,(360,300),interpolation=cv.INTER_CUBIC)
    # Standardize to exactly 23 pixels per cell.
    pic=cv.resize(pic,(276,230),interpolation=cv.INTER_CUBIC)
    l=cv.cvtColor(pic,cv.COLOR_BGR2GRAY).astype('f')
    hsv=cv.cvtColor(pic,cv.COLOR_BGR2HSV)
    m=l.reshape(10,23,12,23).transpose(0,2,1,3)
    active=m[:,:,1:22,1:22].mean((2,3))>38
    mask=sum(1<<int(i) for i in np.flatnonzero(active))
    if not mask:return []
    recovered=dark_centres(pic,large,hsv,active) if poses else {}
    holes=0
    for cell in recovered.values():holes|=cell
    mask|=holes
    def lines(a):
        h,w=a.shape
        return edge(np.stack([a[:,k-4:k+4].reshape(h//23,23,8)[:,2:21] for k in range(23,w,23)],1))
    v=np.pad(lines(l),((0,0),(1,1)),constant_values=2.)
    h=np.pad(lines(l.T).T,((1,1),(0,0)),constant_values=2.)
    @lru_cache(None)
    def options(i):
        y,x=divmod(i,12)
        out=[]
        for w,d in SHAPES:
            if x+w>12 or y+d>10:continue
            bits=rect(x,y,w,d)
            if bits&mask!=bits or (bits&holes and bits not in recovered):continue
            sides=np.r_[h[y,x:x+w],h[y+d,x:x+w],v[y:y+d,x],v[y:y+d,x+w]]
            middle=np.r_[h[y+1:y+d,x:x+w].ravel(),v[y:y+d,x+1:x+w].ravel()]
            geom=np.minimum(0,sides).sum()*.5-np.maximum(0,middle).sum()
            a=hsv[y*23+2:(y+d)*23-2,x*23+2:(x+w)*23-2]
            g,c=colour(np.vstack((a[:2].reshape(-1,3),a[-2:].reshape(-1,3),a[:,0:2].reshape(-1,3),a[:,-2:].reshape(-1,3))))
            idx=POOL[g,w,d]
            if not len(idx):continue
            out.append((geom,c,g,w,d,bits,idx))
        if not out:return []
        out.sort(key=lambda a:a[0]+2*a[1],reverse=True)
        if poses:
            # Strong rim colour can rescue shapes cut by a dark animated
            # edge. The beam width and the occupied mask stay fixed.
            out=out[:1]+[a for a in out[1:] if a[1]>=.60]
        else:
            out=[a for a in out if a[0]+2*a[1]>=out[0][0]+2*out[0][1]-5.0][:4]
        crops=[chip for _,_,_,w,d,_,_ in out for chip in descriptor(pic,x,y,w,d)]
        emb=feature(crops).reshape(len(out),-1,384)
        ans=[]
        for vec,(e,c,g,w,d,bits,idx)in zip(emb,out):
            score=(vec@refs()[idx].T).max(0)
            rank=np.argsort(-score)
            fits=tuple((int(idx[k]),round(float(score[k]),4))for k in rank[:4])
            if poses and g in ('S','Z') and c>=.6:
                tile=large[30*y:30*(y+d),30*x:30*(x+w)]
                leader=fits[0][0] if fits[0][1]>=.82 else None
                hit=catalog_pose(tile,dict(q=g,w=w,h=d),settlement_leader=leader)
                if hit:
                    fits=((hit[0],hit[1]),)
            sim=fits[0][1]
            cost=.45*float(e)+4*(sim-.94)+2*min(.0,c-.72)
            # Penalize explaining one object as several weak fragments.
            if poses:cost+=min(0,sim-.66)*10
            ans.append((cost,bits,(x,y,w,d,g,round(float(c),3),fits)))
        return ans
    states={mask:(0.,[])}
    for i in range(mask.bit_length()):
        bit=1<<i
        if not any(rem&bit for rem in states):continue
        merged={rem:t for rem,t in states.items() if not rem&bit}
        for rem,(prev,ts) in states.items():
            if not rem&bit:continue
            for cost,bits,t in options(i):
                if rem&bits!=bits:continue
                key=rem^bits
                if key not in merged or prev+cost>merged[key][0]:merged[key]=prev+cost,ts+[t]
        states=dict(sorted(merged.items(),key=lambda k:-k[1][0])[:12])
    rows=states.get(0,(None,[]))[1]
    # A price badge can cover a corner of a tiny icon. Resample only a
    # separated near miss on the chosen board, without using the receipt.
    for i,(x,y,w,d,g,c,fits) in enumerate(rows):
        if (w,d)!=(1,1) or c<.6 or len(fits)<2:continue
        j,s=fits[0]
        if not (.49<=s<.52 and s-fits[1][1]>=.20):continue
        chips=[cv.resize(cv.getRectSubPix(pic,(size,size),(23*x+11+dx,23*y+11+dy)),
                         (16,16),interpolation=cv.INTER_AREA)
               for size in range(15,26) for dx in (-1,0,1) for dy in (-1,0,1)]
        scores=(feature(chips)@refs().T).max(0)
        if int(scores.argmax())!=j or scores[j]<.52:continue
        eligible=POOL[g,w,d]
        if scores[j]-scores[eligible[eligible!=j]].max(initial=0)<.20:continue
        if scores[j]-np.partition(scores,-2)[-2]<.075:continue
        rows[i]=(x,y,w,d,g,c,((j,round(float(scores[j]),4)),)+fits[1:])
    return rows
