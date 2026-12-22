"""Decode boundaries before grade. Input 300x360 BGR. Output geometry only."""
import numpy as np
import cv2 as cv

def describe(a):
    # Pool over corners, edges and centre, preserving dashed vs solid strokes.
    hsv=cv.cvtColor(a,cv.COLOR_BGR2HSV)
    def split(x):
        return x.reshape(10,30,12,30,-1).transpose(0,2,1,3,4).reshape(120,30,30,-1)
    c=split(a).astype('f')
    h,s,v=split(hsv).transpose(3,0,1,2)
    core=c[:,4:-4,4:-4]
    stats=[core.mean((1,2)),core.std((1,2)),np.median(core,(1,2))]
    for l,r in [(0,12),(13,40),(41,90),(91,122),(123,154),(155,179)]:
        mask=((h>=l)&(h<=r)&(s>=50)&(v>=45))
        stats.append(mask[:,4:-4,4:-4].mean((1,2))[:,None]*150)
    sides=[]
    for p in (c,c[:,::-1],c.transpose(0,2,1,3),c.transpose(0,2,1,3)[:,::-1]):
        z=p[:,0:5,5:25].max(1)
        sides.append(np.c_[z.mean(1),z.std(1),z.min(1)])
    stats.extend([np.min(sides,0),np.max(sides,0),np.mean(sides,0)])
    def edges(x):
        y,w=x.shape[:2]
        z=np.stack([x[:,i-6:i+6] for i in range(30,w,30)],1)
        z=z.reshape(y//30,30,w//30-1,12,3).transpose(0,2,1,3,4)[:,:,5:25].astype('f')
        u=np.median(z,2)
        return np.concatenate([u,z.std(2),u-u.mean(2,keepdims=True)],3)
    return np.hstack(stats).astype('f')/128,np.vstack([edges(a).reshape(110,-1),edges(a.transpose(1,0,2)).transpose(1,0,2,3).reshape(108,-1)])/128

def forward(net,k,x):
    m,s,w,b1,v,b2,u,b3=[net[k+str(i)] for i in range(8)]
    def act(a):return a/(1+np.exp(-a.clip(-60,60)))
    a=act(((x-m)/s)@w.T+b1)
    a=act(a@v.T+b2)@u.T+b3
    p=np.exp(a-a.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)

def cpu_fields(net,a):
    assert a.shape==(300,360,3)
    x,e=describe(a)
    p=forward(net,'x',x)
    link=forward(net,'e',e)[:,1]
    lum=a.max(2)
    center=lum.reshape(10,30,12,30).transpose(0,2,1,3)[:,:,5:25,5:25]
    fraction=(center>60).mean((2,3)).ravel()
    def seams(v):
        y,w=v.shape
        z=np.stack([v[:,i-3:i+4] for i in range(30,w,30)],1)
        z=z.reshape(y//30,30,w//30-1,7)[:,5:25]
        profile=np.median(z,1)
        return profile.min(2)/np.maximum(1,profile.max(2))
    strength=np.r_[seams(lum).ravel(),seams(lum.T).T.ravel()]
    return p,link,fraction,strength

def decode(net,a,weak_dashes=None,backend=None):
    if backend is None:
        p,link,fraction,strength=cpu_fields(net,a)
    else:
        p,link,fraction,strength=backend.fields(a)
        # Different reductions may move an ambiguous vote across a threshold.
        # Re-evaluate only if the vote can change the discrete decision.
        near_cell=(fraction>.32)&(fraction<=.72)&(np.abs(p[:,0]-.5)<.0005)
        near_link=(strength>.30)&(strength<=.42)&(np.abs(link-.8)<.0005)
        if (near_cell.any() or near_link.any() or
            (weak_dashes is not None and (np.abs(p[:,1:7].sum(1)-.90)<.0005).any())):
            p,link,fraction,strength=cpu_fields(net,a)
            backend.rechecks+=1
    active=set(np.flatnonzero((fraction>.72)|((fraction>.32)&(p[:,0]<.5))).tolist())
    same=(strength>.42)|((strength>.30)&(link>.8))
    boxes=[]
    while active:
        i=min(active);group=[i];active.remove(i)
        for j in group:
            y,x=divmod(j,12)
            for h,idx,ok in [(j+1,y*11+x,x<11),(j+12,110+j,y<9),(j-1,y*11+x-1,x>0),(j-12,98+j,y>0)]:
                if ok and h in active and same[idx]:
                    active.remove(h);group.append(h)
        y,x=divmod(i,12)
        w=max(j%12 for j in group)-x+1;h=max(j//12 for j in group)-y+1
        if min(j%12 for j in group)!=x or len(group)!=w*h or w*h>12:continue
        boxes.append((x,y,w,h))
    tiles=[]
    shapes=backend.rims(boxes) if boxes and backend is not None else None
    for j,(x,y,w,h) in enumerate(boxes):
        i=12*y+x
        if shapes is None:
            t=classify(a[30*y:30*(y+h),30*x:30*(x+w)],x,y,w,h)
        else:
            hue,sat,val,dashed=shapes[j]
            t=grade(x,y,w,h,hue/2,sat/2,val/2,dashed)
        if t:
            tiles.append(t)
            # Compression can erase the repeating stroke gaps. Retain a
            # second opinion for the glyph reader; by itself a cell vote
            # can never downgrade a solid single-cell picture.
            if (weak_dashes is not None and w*h==1 and t.get('w') and t.get('q')
                and p[i,1:7].sum()>.90):
                weak_dashes.add((x,y))
    return tiles

def classify(a,x,y,w,h):
    tr=a.transpose(1,0,2)
    sides=[v[:5,5:-5] for v in (a,a[::-1],tr,tr[::-1])]
    rim=np.concatenate([v[2:5].reshape(-1,3) for v in sides])
    hsv=cv.cvtColor(rim.reshape(-1,1,3),cv.COLOR_BGR2HSV)[:,0]
    hue,sat,val=np.median(hsv,0)
    dashed=False
    if w*h==1:
        # A dotted stroke alternates bright and dark every ~3 pixels.
        # Compare half-period contrast with full-period residual.
        lines=np.stack([v.max((0,2)) for v in sides]).astype(float)
        half=np.abs(lines[:,3:]-lines[:,:-3]).mean(1)
        full=np.abs(lines[:,6:]-lines[:,:-6]).mean(1)
        dashed=np.count_nonzero((half>16)&(half>1.3*full))>=3
    return grade(x,y,w,h,hue,sat,val,dashed)

def grade(x,y,w,h,hue,sat,val,dashed):
    if val<55 or (sat<60 and val>190):return
    t=dict(x=x,y=y)
    if sat>=60:
        # Circular distance, including reds which straddle hue 0.
        centers=np.array([70,108,138,25,0])
        dist=np.abs(centers-hue)
        t['q']='CBASZ'[np.minimum(dist,180-dist).argmin()]
    if not dashed:t.update(w=w,h=h)
    return t

# The same two weight sets serve the CUDA and NumPy paths.
from pathlib import Path
import hashlib
from io import BytesIO
import zipfile

WEIGHTS=Path(__file__).resolve().parent/'models'/'contour_v2.npz'
SHA256='685b0c55f1bf91dce909a3e588eb99f5e359b4a22c821957f5d44b31b3e9a47d'
NAME='contour-v2'

def weights(path=WEIGHTS):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=SHA256:
        raise ValueError('格盘模型校验失败')
    with np.load(BytesIO(data),allow_pickle=False) as z:
        net={k:z[k] for k in z.files}
    for key,n,m in [('x',42,13),('e',108,2)]:
        shapes=[(n,),(n,),(96,n),(96,),(64,96),(64,),(m,64),(m,)]
        for i,shape in enumerate(shapes):
            v=net[key+str(i)]
            if v.shape!=shape or not np.isfinite(v).all() or (i==1 and np.any(v<=0)):
                raise ValueError('格盘模型参数异常')
            v.flags.writeable=False
    return net

def cuda_fallback(error, live=False):
    """Privacy-safe reason and optional CUDA code for diagnostics and UI."""
    import re
    match=re.fullmatch(r'cu[A-Za-z0-9_]+ (\d{1,5})',error or '')
    code=int(match[1]) if match else None
    reason={2:'memory',35:'driver_version',100:'no_device',209:'kernel',222:'kernel',
            803:'driver_version',804:'driver_version'}.get(code)
    if not reason:
        if live:reason='runtime'
        elif error in ('OSError','FileNotFoundError'):reason='driver'
        elif error in ('CUDA parity','CUDA glyph parity','PTX checksum','CUDA rim parity'):reason='self_test'
        else:reason='initialization' if error else 'not_initialized'
    return reason,code


class Decoder:
    def __init__(self,path=WEIGHTS):
        self.error=None
        self.net=None
        self.cache=None
        self.used=False
        self.backend=None
        self.cuda_error=None
        self.grid_cuda_calls=0
        self.cuda_failed_live=False
        self.cpu_requested=False
        try:
            net=weights(path)
            probe=np.zeros((300,360,3),np.uint8)
            if decode(net,probe):raise ValueError('格盘空白检测失败')
            self.net=net
        except (OSError,ValueError,KeyError,zipfile.BadZipFile,cv.error) as e:
            self.error=type(e).__name__

    def enable_cuda(self):
        """Called by the single desktop analysis worker, never by an import."""
        if self.backend is not None:return True
        if self.net is None or self.cuda_error:return False
        import os
        self.cpu_requested=os.environ.get('AUCTION_GRID_RUNTIME','').lower()=='cpu'
        if self.cpu_requested:return False
        backend=None
        try:
            from contour_cuda import CudaGrid
            backend=CudaGrid(self.net)
            # Exercise both networks, chroma, vertical and horizontal edges
            # before assigning any real observations to a GPU.
            sample=np.random.default_rng(30).integers(0,256,(300,360,3),dtype=np.uint8)
            sample[::30]=0
            sample[80:170,180:210]=24
            ref=cpu_fields(self.net,sample)
            test=backend.fields(sample)
            if (not all(np.allclose(a,b,atol=.0005,rtol=0) for a,b in zip(ref[:2],test[:2]))
                or not all(np.array_equal(a,b) for a,b in zip(ref[2:],test[2:]))):
                raise ValueError('CUDA parity')
            backend.check_extras(sample)
        except Exception as exc:
            self.cuda_error=self.diagnostic(exc)
            self.release(backend)
            return False
        self.cache=None
        self.used=False
        self.backend=backend
        return True

    @staticmethod
    def diagnostic(exc):
        return str(exc)[:72] if isinstance(exc,(RuntimeError,ValueError)) else type(exc).__name__

    @staticmethod
    def release(backend):
        if backend is not None:
            try:backend.close()
            except (RuntimeError,AttributeError,OSError):pass

    def disable_cuda(self,exc):
        self.cuda_failed_live=True
        self.used=False
        self.cuda_error=self.diagnostic(exc)
        self.close()

    def close(self):
        backend,self.backend=self.backend,None
        self.cache=None
        self.release(backend)

    def status(self):
        backend=self.backend
        reason=code=None
        if backend is None:
            if self.net is None:reason='grid_model'
            elif self.cpu_requested:reason='forced_cpu'
            else:reason,code=cuda_fallback(self.cuda_error,self.cuda_failed_live)
        return dict(fallback=reason,cudaCode=code,model=NAME if self.net is not None else 'legacy-v28',
                    runtime='cuda' if backend is not None else 'numpy-cpu',
                    device=backend.name if backend is not None else None,
                    cudaError=self.cuda_error,weights=SHA256[:12] if self.net is not None else None,
                    used=self.used,error=self.error)

    def read(self,crop,weak_dashes=None):
        if self.net is None:return None
        if crop.shape!=(300,360,3) or crop.dtype!=np.uint8:raise ValueError('格盘输入尺寸或格式异常')
        last=self.cache
        if last is not None and np.array_equal(crop,last[0]):
            if weak_dashes is not None:weak_dashes.update(last[2])
            return [t.copy() for t in last[1]]
        weak=set()
        try:
            if self.backend is not None:
                try:
                    tiles=decode(self.net,crop,weak,self.backend)
                    self.grid_cuda_calls+=1
                except Exception as exc:
                    # Drop the failed backend once. Retry the original pixels,
                    # never the previous frame or a partially decoded result.
                    self.disable_cuda(exc)
                    weak.clear()
                    tiles=decode(self.net,crop,weak)
            else:
                tiles=decode(self.net,crop,weak)
        except (ValueError,IndexError,FloatingPointError,cv.error) as error:
            self.error=type(error).__name__
            self.cache=None
            return None
        self.used=True
        if weak_dashes is not None:weak_dashes.update(weak)
        self.cache=crop.copy(),tuple(t.copy() for t in tiles),frozenset(weak)
        self.error=None
        return tiles

decoder=Decoder()
