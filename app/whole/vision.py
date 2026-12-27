from frames import *
from board import source,training_image,predict
from collections import Counter
from contour_v2 import decoder
TYPES=['战术装备','工业物资','珠宝饰品','音像文件','收藏纪念','日用服饰']
def portrait(im,seat):
    y=[97,173,248,323][seat];return im[y-30:y+29,37:99]
def vec(a):
    x=cv.resize(a[12:50,11:51],(16,14),interpolation=cv.INTER_AREA).astype('float32')
    return ((x-x.mean())/(x.std()+.01)).flatten()
def token(im,t,n=0):
    x=round(118+30*(t['x']+t.get('w',1)/2));y=round(105+30*(t['y']+t.get('h',1)/2))
    return im[y-11-n:y+11+n,x-11-n:x+11+n]
def grad(a):
    return cv.cvtColor(a,cv.COLOR_BGR2GRAY).astype('float32')
# Indexes refer to development-only normalized portrait descriptors.
SKILLS={1:'轮廓透视',2:'逐级揭示',3:'收藏揭示',4:'线索窃取',5:'品类揭示',6:'额外揭示',7:'免费线索',8:'品质全显',9:'高阶线索',10:'Z级检测',11:'额外线索',12:'贵重检测'}
# Reject dimmed views, overlays and unlabelled extensions.
# The two silver-haired portraits are distinct. 1 and 21 are the same
# high-star agent under different seat badges. 19 is the extra-reveal agent.
IDS={0:5,1:9,3:2,5:5,8:12,9:3,10:7,11:1,12:12,13:4,14:9,16:1,17:11,18:3,19:6,21:9,25:5,26:10,27:2}
data=dict(np.load(HERE/'vectors.npz')) if (HERE/'vectors.npz').exists() else {}
def norm(z):
    z=z-z.mean(axis=-1,keepdims=True)
    return z/(np.linalg.norm(z,axis=-1,keepdims=True)+.001)
def faces(im):
    scores=[data['faces']@vec(portrait(im,j))/data['faces'].shape[1]for j in range(4)]
    return [(IDS.get(int(v.argmax()),0) if v.max()>.73 else 0,round(float(v.max()),2),int(v.argmax()))for v in scores]
def category(im,t):
    # Match only the small monochrome category glyph in the center.
    a=grad(token(im,t,2))
    if a.std()<20:return
    patches=np.lib.stride_tricks.sliding_window_view(a,(22,22)).reshape(-1,484)
    q=(norm(patches)@iconbank.T).max(axis=0)
    scores=[float(q[data['categories']==j].max(initial=0)) for j in range(6)]
    j=int(np.argmax(scores))
    if scores[j]>.82 and scores[j]-sorted(scores)[-2]>.045:return TYPES[j]
def consistent_templates(bank,labels):
    # Leave one out. Quarantine isolated labels contradicted by a cluster
    # of other references. Do not relabel from live or settlement data.
    sim=bank@bank.T
    np.fill_diagonal(sim,-1)
    same=labels[:,None]==labels[None,:]
    own=np.where(same,sim,-1).max(1)
    other=np.where(~same,sim,-1).max(1)
    nearest=labels[sim.argmax(1)]
    backed=((labels[None,:]==nearest[:,None]) & (sim>.85)).sum(1)
    rejected=(other>.93)&(own<.82)&(backed>=3)
    clean=bank.copy()
    clean[rejected]=0
    return clean,tuple(np.flatnonzero(rejected))

if data:
    iconbank,quarantined=consistent_templates(norm(data['stamps'].reshape(-1,484)),data['categories'])
    models=[dict(np.load(HERE.parent/'models'/f))for f in ('cells.npz','edges.npz')]
def single_border(patch):
    # A dashed quality marker has similar fill but repeated gaps along its sides.
    edges=np.stack([p[:5,4:26].max(0) for p in (patch,patch[::-1],patch.T,patch.T[::-1])])
    center=float(np.median(patch[4:-4,4:-4]))
    return center>=39 and int(np.sum((edges.std(1)<9)&(edges.mean(1)>center+18)))>=3

def refine_cells(im,tiles):
    field=im[105:405,118:478]
    lum=cv.cvtColor(field,cv.COLOR_BGR2GRAY)
    hsv=cv.cvtColor(field,cv.COLOR_BGR2HSV)
    occupied=np.zeros((10,12),bool)
    refined=[]
    for t in tiles:
        x,y=t['x'],t['y'];a=x*30;b=y*30;w=t.get('w',1);h=t.get('h',1)
        if t.get('q') in ('S','Z'):
            # Reject dark cells covered only by floating subtitles. A hue
            # correction needs a coloured interior, not the outline highlight.
            core=hsv[b+4:b+h*30-4,a+4:a+w*30-4]
            colored=(core[:,:,1]>80)&(core[:,:,2]>63)
            if colored.mean()<.13:continue
            hue=core[:,:,0]
            if (colored&(hue>=17)&(hue<=39)).mean()>.4:t['q']='S'
        if not t.get('w') and single_border(lum[b:b+30,a:a+30]):t.update(w=1,h=1)
        occupied[y:y+h,x:x+w]=True;refined.append(t)
    cells=lum.reshape(10,30,12,30).transpose(0,2,1,3)
    possible=(cells[:,:,4:-4,4:-4].mean((2,3))>72)&~occupied
    for y,x in zip(*np.where(possible)):
        patch=cells[y,x]
        if not single_border(patch):continue
        t=dict(x=int(x),y=int(y),w=1,h=1)
        if category(im,t):refined.append(t)
    return refined

def dotted_categories(im):
    """Look for the interrupted four-sided frame independently of the
    coloured-cell detector. A neutral icon constrains a point, not an area."""
    field=im[105:405,118:478]
    lum=cv.cvtColor(field,cv.COLOR_BGR2GRAY)
    cells=lum.reshape(10,30,12,30).transpose(0,2,1,3).reshape(-1,30,30)
    # Fast reject before the more expensive glyph matching.
    mid=cells[:,6:24,6:24].mean((1,2))
    ix=np.flatnonzero(mid>72)
    if not ix.size:return []
    a=cells[ix];b=a.transpose(0,2,1)
    edges=np.stack([z[:,:5,4:26].max(1) for z in (a,a[:,::-1],b,b[:,::-1])],1).astype('float32')
    # Multiple bright dashes per edge, not an isolated corner or a solid border.
    lines=(edges.std(2)>18)&(edges.max(2)>mid[ix,None]+32)&((np.abs(np.diff(edges,axis=2))>15).sum(2)>=5)
    points=[]
    for pos in ix[lines.sum(1)>=3]:
        y,x=divmod(int(pos),12)
        core=field[30*y+5:30*y+25,30*x+5:30*x+25]
        if np.ptp(np.median(core,axis=(0,1)))>19:continue
        t=dict(x=x,y=y)
        glyph=category(im,t)
        if glyph:points.append(dict(t,c=glyph))
    return points

class Grid(list):
    # Keep the backend per observation so a successful empty prediction
    # cannot be confused with missing weights or an unavailable decoder.
    def __init__(self,tiles,engine):
        super().__init__(tiles)
        self.engine=engine
        self.dotted=set()
        self.continuous=set()

def border_evidence(field,grid):
    """Read the stroke independently from the item fill on both CV backends.

    In the dark half of a blink one pair of edges may merge with neighbouring
    cells. A periodic pattern on *both opposing edges* is still diagnostic.
    Store positive evidence for solid borders too. A missing gap isn't proof.
    """
    singles=[t for t in grid if t.get('w',1)==t.get('h',1)==1]
    if not singles:return
    x,y=np.array([(t['x'],t['y'])for t in singles]).T
    crops=field.reshape(10,30,12,30,3)[y,:,x]
    lum=crops.max(axis=3)
    tr=lum.transpose(0,2,1)
    edge=np.stack([p[:,:5,5:25].max(1) for p in (lum,lum[:,::-1],tr,tr[:,::-1])],axis=1).astype(np.int16)
    half=np.abs(edge[:,:,3:]-edge[:,:,:-3]).mean(axis=2)
    full=np.abs(edge[:,:,6:]-edge[:,:,:-6]).mean(axis=2)
    strong=(half>22)&(half>2*full)
    dashed=strong.reshape(-1,2,2).all(axis=2).any(axis=1)
    center=np.median(lum[:,5:25,5:25],axis=(1,2)).reshape(-1,1)
    solid=((edge.std(2)<9)&(edge.mean(2)>center+18)).sum(1)>=3
    for t,broken,whole in zip(singles,dashed,solid):
        pos=t['x'],t['y']
        if broken and not whole:
            grid.dotted.add(pos)
            t.pop('w',None);t.pop('h',None)
        elif whole and t.get('w'):
            grid.continuous.add(pos)

def glyph_batch(im,tiles):
    """Only for single-frame board reads; multi-frame voting stays unchanged."""
    lum=cv.cvtColor(im[105:405,118:478],cv.COLOR_BGR2GRAY)
    patches=[];positions=[]
    result=[None]*len(tiles)
    for i,t in enumerate(tiles):
        x=30*t['x']+15*t.get('w',1)
        y=30*t['y']+15*t.get('h',1)
        a=lum[y-13:y+13,x-13:x+13]
        dev=cv.meanStdDev(a)[1][0,0]
        if abs(dev-20)<.001:
            result[i]=category(im,t)
        elif dev>20:
            patches.append(a)
            positions.append(i)
    if patches:
        scores=decoder.backend.symbols(np.stack(patches),iconbank,data['categories'])
        for i,row in zip(positions,scores.tolist()):
            best,second=sorted(row,reverse=True)[:2]
            margin=best-second
            if abs(best-.82)<.0005 or (best>.82 and abs(margin-.045)<.0005):
                result[i]=category(im,tiles[i])
            elif best>.82 and margin>.045:
                result[i]=TYPES[row.index(best)]
    return result

def board(images):
    if not images:return []
    weak=set()
    tiles=decoder.read(images[-1][105:405,118:478],weak)
    engine='contour-v2'
    if tiles is None:
        engine='legacy-v28'
        tiles,_=predict(models,images)
        tiles=refine_cells(images[-1],tiles)
    batch=None
    if len(images)==1 and tiles and decoder.backend is not None and engine=='contour-v2':
        try:batch=glyph_batch(images[0],tiles)
        except Exception as exc:decoder.disable_cuda(exc)
    for i,t in enumerate(tiles):
        if batch is not None:
            v,n=batch[i],1
        else:
            votes=Counter(category(im,t)for im in images)
            v,n=votes.most_common(1)[0]
        if v and 2*n>len(images):
            t['c']=v
            if (t['x'],t['y']) in weak:
                y=105+t['y']*30;x=118+t['x']*30
                patch=cv.cvtColor(images[-1][y:y+30,x:x+30],cv.COLOR_BGR2GRAY)
                if not single_border(patch):
                    t.pop('w',None);t.pop('h',None)
    for t in dotted_categories(images[-1]):
        # A stray interior dash cannot label an independent solid outline.
        container=next((p for p in tiles if p.get('w',1)*p.get('h',1)>1
                  and p['x']<=t['x']<p['x']+p['w'] and p['y']<=t['y']<p['y']+p['h']),None)
        if container is not None and engine=='contour-v2':
            if (container['x'],container['y'])==(t['x'],t['y']) and not container.get('c'):
                container['c']=t['c']
            continue
        tiles=[p for p in tiles if not (p['x']<=t['x']<p['x']+p.get('w',1)
               and p['y']<=t['y']<p['y']+p.get('h',1))]
        tiles.append(t)
    result=Grid(tiles,engine)
    border_evidence(images[-1][105:405,118:478],result)
    return result

