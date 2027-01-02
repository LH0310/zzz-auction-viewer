"""Pixel-scaled presentation for the read-only overlay. No game assets or network."""
import os,sys,math,glob
from functools import lru_cache
from pathlib import Path
from viewer_version import DISPLAY_VERSION as VERSION
from PIL import Image,ImageDraw,ImageFont,ImageColor,ImageChops
from PIL.ImageFont import Layout

# Rasterize vector geometry and reusable type masks at 2x design size.
S=2
VOID='#010203'
BLACK='#08090b'; WHITE='#fafafa'; ASH='#c3c3c6'
YELLOW='#ffda32'; LIME='#d5ff33'; AQUA='#65e8d5'; RED='#ff7363'
DARK='#19191c'; RIM='#424246'
MAP_COLORS={'C':'#61c78b','B':'#58a6ff','A':'#bd88ff','S':'#ffd14d','Z':'#ff6959',None:'#aeb5c1'}
THUMB=(521,41,8)
ZOOM=(19,139,15)

def map_hit(px,py,zoom=False):
    l,t,step=ZOOM if zoom else THUMB
    if l<=px<l+12*step and t<=py<t+10*step:
        return (int((px-l)//step),int((py-t)//step))

R=Image.Resampling
def v(a):return round(a*S)
def box(x,y,r,b):return v(x),v(y),v(r)-1,v(b)-1
def chart_view(x):
    h=x.get('hist') or {}
    plot=h.get('plot')
    if not plot:return x
    return dict(x,hist=plot,q=plot.get('q',x.get('q')))


def chart_fraction(hist, price):
    start=hist['start']
    width=hist['step']*len(hist['mass'])
    tail=hist.get('tail')
    if tail and price>tail[0]:
        extra=price-tail[0]
        price=tail[0]+extra/(1+extra/(hist['step']*len(tail)))
    return (price-start)/width


def chart_edge(hist, index):
    tail=hist.get('tail')
    n=len(hist['mass'])
    if tail:
        linear=n-len(tail)
        if index>=linear:
            return tail[index-linear] if index<n else None
    return hist['start']+index*hist['step']


def show_bid_goal(x):
    return (x.get('phase')=='bid' and bool(x.get('cap')) and bool(x.get('q'))
            and x.get('mode') not in ('stop','done','wait','pass')
            and not (x.get('archived') or x.get('partial') or x.get('subsetNote') or x.get('readOnly')))


def chart_span(x):
    h=x.get('hist') or {}
    # The projected price scale also fixes the pixel width in the final bid.
    axis=h.get('plot') or h
    if axis.get('fixed') or axis.get('tail'):return 184
    if x.get('phase')=='bid':return 290
    return 184 if x.get('uiBoard') or 'below' in h or 'plot' in h else 290


def display_fields(x):
    # Prices and ranks remain in the log. Only visible changes need a repaint.
    out={k:v for k,v in x.items() if k not in ("seq","ms","gridRuntime","continuation","marketInfo","clueLog","priceAge")}
    j=x.get("journal") or {}
    out["journal"]={"ok":j.get("ok"),"grid":{k:(j.get("grid") or {}).get(k) for k in ("error","dropped")}}
    if x.get("phase")=="lot" and x.get("cards") and not (x.get("rush") or {}).get("take"):
        # Repaint only the best available offer. Changes on lower-ranked
        # cards still affect the ranking but need not flash the compact HUD.
        out.pop("lotQuote", None)
        if not (x.get('lotPending') or x.get('readOnly') or x.get('partial') or x.get('lotSkip')):
            priority=x.get('slot') or x.get('lotPriority')
            offer=next((c for c in x["cards"] if priority and c.get("slot")==priority),None)
            if offer and offer.get("fee") and (offer.get("gain") or 0)>0:
                out["lotQuote"]=(offer["fee"],offer["gain"])
        out["cards"]=[dict(c,fee=None,gain=None) for c in x["cards"]]
        out.pop("lotOffer",None)
        out.pop("partial",None)
        if not x.get('partial') and x.get('mode')=='pass':
            out["lotSkip"]=True
        if not x.get("partialPrices") and not x.get("lotPending") and not x.get("slot") and not x.get('lotPriority') and not x.get('lotOwnerUnknown'):
            out.update(mode="read",title="三张均不跟" if out.get('lotSkip') else "核对线索报价",
                       reason="达到上限" if out.get('lotSkip') else "核对新价，暂不换卡")
        if out.get("slot"):
            out["reason"]="按当前报价比较"
        out["limitPanel"]=True
    return out

def cash(n):return '—' if n is None else f'{n:,}'
def wan(n):return '—' if n is None else f'{n/10000:.2f}'.rstrip('0').rstrip('.')+'万'
def median_label(n):return f'{n/10000:.3f}'.rstrip('0').rstrip('.')+'万'
def pct(n):
    if n is None:return '—'
    if 0<n<.001:return '<0.1%'
    if .999<n<1-1e-9:return '>99.9%'
    return f'{100*n:.1f}%'
def signed(n):return '—' if n is None else f'{n:+,}'
def tone(n):return AQUA if n and n>0 else RED if n and n<0 else WHITE

if sys.platform=='win32':
    folder=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    fonts={'body':('msyh.ttc',0),'bold':('msyhbd.ttc',0),'num':('seguibli.ttf',0),'heavy':('seguibl.ttf',0)}
else:
    faces=glob.glob('/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*.asset/AssetData/PingFang.ttc')
    folder=Path('/System/Library/Fonts/Supplemental')
    fonts={'body':(faces[0],7) if faces else ('../STHeiti Medium.ttc',0),'bold':(faces[0],11) if faces else ('../STHeiti Medium.ttc',0),
           'num':('Arial Bold Italic.ttf',0),'heavy':('Arial Black.ttf',0)}

@lru_cache(maxsize=96)
def face(name,size):
    for key in (name,'bold','body'):
        fn,idx=fonts[key]
        try:return ImageFont.truetype(str(folder/fn),size,index=idx,layout_engine=Layout.BASIC)
        except OSError:pass
    return ImageFont.load_default(size=size)

@lru_cache(maxsize=650)
def glyph(text,size,style,slant,stroke,maxw):
    f=face(style,size)
    if maxw and f.getlength(text)>maxw*1.18:
        lo,hi=0,len(text)
        while hi-lo>1:
            mid=(lo+hi)//2
            if f.getlength(text[:mid]+'…')<=maxw:lo=mid
            else:hi=mid
        text=text[:lo]+'…'
    l,t,r,b=f.getbbox(text,stroke_width=stroke)
    a=Image.new('L',(max(1,r-l+4),max(1,b-t+4)))
    ImageDraw.Draw(a).text((2-l,2-t),text,font=f,fill=255,stroke_width=stroke)
    if slant:
        offset=round(a.height*.17)
        a=a.transform((a.width+offset,a.height),Image.Transform.AFFINE,(1,.17,-offset,0,1,0),resample=R.BICUBIC)
    a=a.crop(a.getbbox() or (0,0,1,1))
    if maxw and a.width>maxw:a=a.resize((maxw,a.height),R.LANCZOS)
    return a

@lru_cache(maxsize=180)
def gradient(w,h,start,end):
    a,b=map(ImageColor.getrgb,(start,end))
    strip=Image.new('RGB',(1,h))
    strip.putdata([tuple(round(lo+(hi-lo)*j/max(1,h-1)) for lo,hi in zip(a,b)) for j in range(h)])
    return strip.resize((w,h),R.NEAREST)

@lru_cache(maxsize=220)
def corner(w,h,r):
    mask=Image.new('L',(w,h))
    ImageDraw.Draw(mask).rounded_rectangle((0,0,w-1,h-1),r,fill=255)
    return mask

@lru_cache(maxsize=24)
def density_masks(heights, span):
    """Supersample just the plot so the 4K HUD retains subpixel coverage."""
    scale = 4*S
    size = ((span+2)*scale, 42*scale)
    target = ((span+2)*S, 42*S)
    points = [(round(scale*(1+span*i/(len(heights)-1))), round(scale*(40-38*h/255)))
              for i,h in enumerate(heights)]
    fill = Image.new('L', size)
    edge = Image.new('L', size)
    ImageDraw.Draw(fill).polygon([(scale,41*scale), *points, ((span+1)*scale,41*scale)], fill=255)
    stroke = ImageDraw.Draw(edge)
    stroke.line(points, fill=255, width=round(1.5*scale), joint='curve')
    return fill.resize(target, R.LANCZOS), edge.resize(target, R.LANCZOS)


@lru_cache(maxsize=1)
def cursor_light():
    return Image.radial_gradient('L').resize((v(16),v(16)),R.BILINEAR)


def align_density(old, new):
    """Evaluate the previous outline at the new price coordinates."""
    values = old['density']
    scale = (len(values)-1) / (old['step']*len(old['mass']))
    spacing = new['step']*len(new['mass']) / (len(new['density'])-1)
    def sample(price):
        at = (price-old['start'])*scale
        if not 0 <= at <= len(values)-1:
            return 0
        i = min(int(at),len(values)-2)
        return round(values[i]+(values[i+1]-values[i])*(at-i))
    return tuple(sample(new['start']+i*spacing) for i in range(len(new['density'])))


class DensityMotion:
    """Visual state only. Never insert past estimates into the decision snapshot."""
    duration = 1.35

    def __init__(self):
        self.last = self.source = self.baseline = None
        self.started = 0
        self.history = {}

    def observe(self, x, now):
        if (x.get('mode') in ('done','stop') or x.get('settlementEnded')
            or (x.get('catalogueSupport') or {}).get('conflict') or x.get('venueConflict')):
            self.__init__()
            return
        old = self.last
        if old and any(x.get(k) is not None and old.get(k) is not None and x[k]!=old[k]
                       for k in ('match','venue')):
            self.__init__()
            old = None
        hist = x.get('hist') or {}
        if hist.get('fixed') and not any(hist['mass']):
            self.__init__()
            return
        if not hist.get('density') or not x.get('q'):
            if 'point' in hist:
                self.__init__()
            return
        # A reveal may produce a provisional curve before all marked tiles
        # are read. Use the same pre-clue snapshot as the clue receipt.
        if old:
            self.history[tuple(old['q'])]=dict(hist=old['hist'],q=old['q'])
            if len(self.history)>24:
                del self.history[next(iter(self.history))]
        if not old:
            self.last = x
            return
        if x.get('phase')=='bid' or x.get('risk'):
            self.source = self.baseline = None
            self.last = x
            return
        if old['hist']==hist and old['q']==x['q']:
            if x.get('round') is not None and x.get('round')!=old.get('round'):
                self.baseline=None
            return
        # Retarget from what is on screen. A refinement must not replace the
        # pre-clue reference with its first, short-lived estimate.
        evidence=('facts','uiBoard','closed','identified','anchors','gradeFact','rare','reveal')
        clue=x.get('clueUpdate') or {}
        if clue.get('applied') and clue.get('fresh') and clue.get('before'):
            self.baseline=self.history.get(tuple(clue['before']))
        elif old.get('round')!=x.get('round') or (clue and not clue.get('applied')):
            self.baseline=None
        elif any(old.get(k)!=x.get(k) for k in evidence) or (x.get('receipts') and old.get('receipts')!=x.get('receipts')):
            self.baseline=old
        self.source = self.snapshot(now,old)
        self.started = now
        self.last = x

    def snapshot(self, now, x):
        target=x['hist']
        if self.source is None or now-self.started>=self.duration:
            return target,x['q']
        before,q=self.source
        t=max(0,(now-self.started)/self.duration)
        ease=t*t*(3-2*t)
        def blend(a,b):
            return a+(b-a)*ease
        # Interpolate the price axis too. Rescaling the old outline to the
        # new domain on the first frame makes it jump even with zero easing.
        width=blend(before['step']*len(before['mass']),target['step']*len(target['mass']))
        axis=dict(target,start=blend(before['start'],target['start']),step=width/len(target['mass']))
        axis['density']=tuple(round(blend(a,b)) for a,b in zip(before['density'],target['density']))
        return axis,tuple(blend(a,b) for a,b in zip(q,x['q']))

    def view(self, x, now, hover=False):
        if not self.last:
            return x
        proof=x.get('catalogueSupport') or {}
        checking=(x.get('readOnly') and x.get('refining') and x.get('venue')
                  and x.get('venue')==self.last.get('venue'))
        if (proof.get('conflict') or x.get('venueConflict') or (proof and not checking)
            or x.get('settlementEnded') or x.get('venue')!=self.last.get('venue')):
            return x
        current=x
        if not (x.get('hist') or {}).get('density') or not x.get('q'):
            if (x.get('match') is not None and x.get('match')==self.last.get('match')
                and (x.get('mode') in ('wait','read','hold') or (checking and x.get('mode')=='pass'))
                and not x.get('risk')
                and not x.get('bid') and not x.get('economics') and not x.get('q')
                and x.get('phase')!='settle' and (x.get('phase')!='bid' or checking)
                and not x.get('hist')):
                current=self.last
                x=dict(x,_previous=(current['hist'],current['q'],bool(current.get('uiBoard'))))
            else:
                return x
        if hover and current is x:
            self.source=None
            return x
        if self.source is not None and now-self.started>=self.duration:
            self.source=None
        if self.source is None and self.baseline is None:
            return x
        axis,q=self.snapshot(now,current)
        prior=self.baseline
        ghost=align_density(prior['hist'],axis) if prior else tuple(axis['density'])
        result=dict(x,_motion=(tuple(axis['density']),ghost,170 if prior else 0),_axis=(axis,q))
        if prior:
            result['_delta']=current['q'][2]-prior['q'][2]
        if self.source is not None:
            t=max(0,(now-self.started)/self.duration)
            result['_cursor']=(q[2],math.sin(math.pi*t)**2)
        return result


class Paint:
    def __init__(self,im):
        self.im=im;self.d=ImageDraw.Draw(im)
    def rect(self,x,y,r,b,c,rad=0):
        if v(r)<=v(x) or v(b)<=v(y):return
        if isinstance(c,tuple):
            w=v(r)-v(x);h=v(b)-v(y)
            self.im.paste(gradient(w,h,*c),(v(x),v(y)),corner(w,h,v(rad)) if rad else None)
        else:self.d.rounded_rectangle(box(x,y,r,b),v(rad),fill=c)
    def poly(self,points,c):
        self.d.polygon([(v(x),v(y)) for x,y in points],fill=c)
    def line(self,points,c,width=1):
        self.d.line([(v(x),v(y)) for x,y in points],fill=c,width=v(width),joint='curve')
    def dot(self,x,y,r,c):self.d.ellipse(box(x-r,y-r,x+r,y+r),fill=c)
    def txt(self,x,y,text,px=13,c=WHITE,style='bold',limit=0,align='l',italic=False,stroke=0,shadow=False):
        if text is None or not str(text).strip():return 0
        text=str(text).replace('\n',' ')
        # Double stroking the small YaHei glyphs fills their counters.
        if style=='bold' and px<=17:stroke=0
        mask=glyph(text,v(px),style,italic,v(stroke),v(limit))
        offset={'l':0,'r':mask.width,'c':mask.width//2}[align]
        i,j=v(x)-offset,v(y)-mask.height//2
        if shadow:self.im.paste(BLACK,(i+1,j+v(1.5),i+mask.width+1,j+v(1.5)+mask.height),mask)
        ink=gradient(mask.width,mask.height,*c) if isinstance(c,tuple) else c
        self.im.paste(ink,(i,j,i+mask.width,j+mask.height),mask)
        return mask.width/S
    def well(self,x,y,r,b,rad=8,fill=('#262629','#131316')):
        self.rect(x,y,r,b,('#070708','#56575b'),rad)
        self.rect(x+1,y+1,r-1,b-1,BLACK,rad-1)
        self.rect(x+2,y+2,r-2,b-2,fill,rad-2)
    def icon(self,x,y,name,c,size=1):
        def pts(*a):return [(x+size*i,y+size*j) for i,j in zip(a[::2],a[1::2])]
        def p(*a):self.poly(pts(*a),c)
        def l(*a):self.line(pts(*a),c,max(1.5,1.7*size))
        if name=='exit':
            l(-4,-4,4,4);l(-4,4,4,-4)
        elif name=='pause':
            for i in (-4,1):self.rect(x+i,y-4.5,x+i+3,y+4.5,c,.5)
        elif name=='play':p(-3,-5,5,0,-3,5)
        elif name=='details':
            for i,h in enumerate([0,-5,-2]):self.rect(x-5+4*i,y+h,x-2.5+4*i,y+5,c,.6)
        elif name=='prefs':
            for i,j in ((-3,-2),(3,2)):
                l(-5,i,5,i);self.dot(x+j,y+i,2.2,c)
        elif name in ('expand','fold'):
            k=1 if name=='expand' else -1
            l(-5,-2*k,0,2*k,5,-2*k)
        elif name=='hammer':
            p(-8,-3,-1,-10,5,-4,-2,3)
            l(-10,-3,-1,-12);l(-2,5,7,-4)
            p(0,0,2,-2,10,6,8,9)
            l(-10,9,0,9);l(-8,7,-2,7)
        elif name=='arrow':
            for u in (-5,1):p(u-2,-6,u+2,-6,u+6,0,u+1,6,u-3,6,u+2,0)
        elif name=='tick':l(-5,0,-2,3,5,-4)
        elif name=='eye':
            l(-6,0,-3,-3,0,-4,3,-3,6,0,3,3,0,4,-3,3,-6,0);self.dot(x,y,2,c)
    def screw(self,x,y):
        self.dot(x,y+.5,3.5,'#adadb0');self.dot(x,y,3.5,BLACK)
        self.dot(x,y,2.5,'#48484b');self.line([(x-1.5,y+1),(x+1.5,y-1)],BLACK,1)
    def stripe(self,x,y,n,col,sz=8):
        for j in range(n):
            a=x+6*j
            self.poly([(a,y+sz),(a+4,y),(a+7,y),(a+3,y+sz)],col)
    def logo(self,x,y):
        self.dot(x,y,14,BLACK);self.dot(x,y,12.5,'#fff099');self.dot(x,y+.5,12,YELLOW)
        self.icon(x,y+.5,'hammer',BLACK,.78)
    def finish(self,scale,radius=15):
        w,h=round(self.im.width*scale/S),round(self.im.height*scale/S)
        arr=self.im.resize((w,h),R.LANCZOS)
        # A binary outside mask prevents chroma-key fringes on the desktop.
        arr.paste(VOID,(0,0,w,h),corner(w,h,round(radius*scale)).point(lambda n:255-n))
        return arr

@lru_cache(maxsize=4)
def base(w,h):
    im=Image.new('RGB',(v(w),v(h)),BLACK)
    a=Paint(im)
    a.rect(1,1,w-1,h-1,('#dedcdd','#5d5d60'),15)
    a.rect(2.5,2.5,w-2.5,h-2.5,('#a3a2a4','#555457'),13.5)
    a.rect(3,3,w-3,36,('#c1bfc1','#807f83'),12)
    for j in range(19,w-25,7):
        a.line([(j,33),(j+12,4)],'#a2a1a4',.5)
    if h==38:
        a.well(5,4,174,34,15)
        return im
    a.well(6,5,311,33,14,('#303033','#111114'))
    a.well(6,36,309,126,10,('#2d2d31','#141417'))
    a.well(312,36,626,126,10,('#202024','#101013'))
    for y in range(43,93,4):
        for x in range(187+(y%8),303,6):
            a.dot(x,y,.6,'#38383a')
    for y in (73,83,93,103):
        for i in range(326,614,6):a.rect(i,y,i+3,y+.6,'#39393d')
    for x in range(22,292,5):a.rect(x,99,x+3,99.5,'#46464a')
    if h>132:
        a.well(6,129,626,298,10,('#222225','#121214'))
        a.rect(13,159,618,160,'#070708')
        a.rect(13,160,618,160.6,'#3a3a3d')
        a.rect(13,239,618,240,'#070708')
        a.rect(13,240,618,240.6,'#3a3a3d')
    return im

class HUD(Paint):
    def __init__(self,compact=False,expanded=False,hover=None):
        self.w,self.h=(420,38) if compact else (632,304 if expanded else 132)
        super().__init__(base(self.w,self.h).copy())
        self.hover=hover;self.buttons=[]
    def button(self,x,y,w,name,label,icon='',active=False,h=25,alert=False):
        hot=self.hover==name
        self.buttons.append((x,y,w,h,name))
        r=x+w;b=y+h;mid=y+h/2
        self.rect(x,y,r,b,('#303033','#c5c5c8'),h/2)
        self.rect(x+1,y+1,r-1,b-1,BLACK,h/2-1)
        bkg=(('#ff947a','#ff5547') if alert else ('#fff384','#ffd120')) if hot or active else ('#39393c','#0a0a0d')
        self.rect(x+2.5,y+2.5,r-2.5,b-2.5,bkg,h/2-2.5)
        col=BLACK if hot or active else WHITE
        if icon:self.icon(x+12 if label else x+w/2,mid,icon,col)
        if label:self.txt(x+w/2+(6.5 if icon else 0),mid,label,12.5,col,'bold',w-(23 if icon else 8),'c',True)
    def header(self,x,paused=False,updating=False,settings=False):
        self.logo(21,19)
        self.txt(40,18.5,x.get('venue') or '待确认',15,WHITE,'bold',47,'l',True,.5)
        self.rect(90,12,91,26,'#59595d')
        self.txt(101,19,x.get('hero') or '拍卖助手',13.5,WHITE,'bold',64)
        self.dot(179,19,14,BLACK);self.dot(179,19,12.5,YELLOW);self.dot(179,19,10.5,DARK)
        if x.get('round'):self.txt(179,19,str(x['round']),18,WHITE,'num',18,'c',False,.5)
        else:self.icon(179,19,'details',YELLOW)
        scene=dict(bid='终拍',buy='选购',lot='线索竞拍',pub='公示',settle='结算').get(x.get('phase'),'待机')
        self.txt(198,18.5,scene,14,YELLOW,'bold',56,'l',True,.5)
        trace=(x.get('journal') or {}).get('grid') or {}
        flag='日志异常' if (x.get('journal') or {}).get('ok') is False else '格盘缺帧' if trace.get('error') or trace.get('dropped') else '局后更新' if updating else (f"#{x['match']:02d}" if type(x.get('match'))==int else VERSION)
        if x.get('archiveWarning') and flag[0] in '#vd':flag=x['archiveWarning']
        if x.get('secondsLeft') is not None and flag[0] in '#vd':
            flag=str(x['secondsLeft'])+'s'
        self.txt(303,19,flag,11 if len(flag)>=4 else 12,ASH if flag[0] in '#vd' else YELLOW,'bold',45,'r')
        # Keep button positions stable when refresh is unavailable between rounds.
        can_refresh=x.get('match') and not (paused or settings or x.get('mode')=='done' or x.get('phase')=='settle')
        controls=[('expand','收起' if self.h>132 else '展开'),('refresh','刷新'),
                  ('details','详情'),('pause','继续' if paused else '暂停'),('prefs','设置')]
        for i,(cmd,label) in enumerate(controls):
            if cmd=='refresh' and not can_refresh:
                if settings:continue
                cmd,label='logs','日志'
            self.button(318+56*i,6,50,cmd,label,active=(cmd=='pause' and paused or cmd=='prefs' and settings))
        self.button(598,6,28,'exit','','exit',alert=True)
    def standby(self,title,paused):
        self.logo(21,19)
        self.txt(40,19,title,13,YELLOW if paused else WHITE,'bold',123,'l',True)
        for a,w,cmd,label,icon in [(176,49,'expand','展开',''),(227,49,'details','详情',''),(278,50,'logs','日志',''),(330,54,'pause','继续' if paused else '暂停','play' if paused else 'pause'),(386,27,'exit','','exit')]:
            self.button(a,6.5,w,cmd,label,icon,cmd=='pause' and paused,alert=cmd=='exit')
    def tag(self,label,colour=YELLOW,width=89):
        self.poly([(18,49),(19+width,49),(13+width,73),(12,73)],BLACK)
        self.poly([(19,47),(19+width,47),(13+width,71),(13,71)],colour)
        self.txt(16+width/2,59,label,16,BLACK,'bold',width-12,'c',True)
    def action(self,x,note):
        phase=x.get('phase')
        cards=x.get('cards') or []
        selected=next((c for c in cards if c.get('slot')==x.get('slot')),None)
        rush=x.get('rush') or {}
        rc=x.get('receipt') or {}
        mode=x.get('mode');title=x.get('title') or '正在启动'
        reason=x.get('reason') or ''
        if x.get('freeScenarios'):
            self.txt(17,53,'免费选购 · 分场初算',16,YELLOW,'bold',282)
            for i,(room,result) in enumerate(x['freeScenarios'].items()):
                slot=result['slot']
                label=f"第{slot}张" if slot else '未定'
                self.txt(18+98*i,82,room,13,ASH,'bold',94)
                self.txt(18+98*i,106,label,18,WHITE,'bold',94)
            return
        if x.get('earlyClue'):
            early=x['earlyClue']
            for i,value in enumerate(early['caps']):
                center=59+i*99
                tone=YELLOW if early['slot']==i+1 else WHITE
                self.txt(center,52,str(i+1)+' 号暂估',12,ASH,'bold',91,'c')
                self.txt(center,76,cash(value),19,tone,'bold',92,'c')
            note=' · 已领拍勿加' if phase=='lot' else ' · 复核中'
            self.txt(17,108,early['label']+note,13,YELLOW,'bold',305)
            return
        if x.get('quickQuote'):
            for i,value in enumerate(x['quickQuote']['caps']):
                center=59+i*99
                self.txt(center,52,str(i+1)+' 号参考',12,ASH,'bold',91,'c')
                self.txt(center,76,cash(value) if value is not None else ("待核" if i in x["quickQuote"].get("sparse",()) else "同价件少"),19,WHITE,'bold',92,'c')
            self.txt(17,108,reason if '暂' in reason else title+' · 复核中',13,YELLOW,'bold',310)
            return
        if x.get('limitPanel') or x.get('partialPrices'):
            for i,c in enumerate(cards[:3]):
                left=14+i*99
                focus=c.get('slot') in (x.get('slot'),x.get('lotPending'),x.get('lotPriority'),None if x.get('lotPending') else x.get('partialSlot'))
                tone=YELLOW if focus else WHITE
                self.txt(left+45,51,str(i+1)+(' 号暂估' if c.get('valueStable') is False else ' 号上限'),12,tone,'bold',90,'c')
                value=c.get('budget')
                label=cash(value) if value or x.get('lotUncertain') else ('跳过' if value==0 else '待核')
                self.txt(left+45,72,label,19,tone,'bold',91,'c')
            if x.get("lotPending"):
                reason=f"第 {x['lotPending']} 张竞价中 · 勿切换"
            elif x.get("partialPrices"):
                reason=title
            elif x.get("lotUncertain"):
                reason=f"收益未定 · 第 {x['tentativeSlot']} 张暂估 {x['tentativeNet']:+,}"
            elif selected:
                reason=f"优先第 {x['slot']} 张 · 领先时勿加"
            elif x.get('lotPriority'):
                reason=f"未领拍优先第 {x['lotPriority']} 张 · 已领拍勿换卡"
            elif x.get('lotOwnerUnknown'):
                reason='领拍状态待确认 · 勿加价或换卡'
            elif x.get('clueConsensus') and not x.get('lotSkip'):
                reason='线索收益待确认 · 暂观望'
            elif x.get('lotSkip'):
                reason='都不跟 · 当前报价已达各自上限'
            else:
                reason='核对新价 · 暂不换卡'
            note='按上限减当前报价排序' if not x.get('lotPending') else '等待结果，勿重复出价'
            if (x.get('partialPrices') or x.get('lotOwnerUnknown')) and not x.get('lotPending'):
                note=x.get('reason','')
            if x.get('lotUncertain') and not x.get('lotPending'):
                note='报价仍在估值误差范围内 · 已领拍勿加'
            if x.get('lotQuote'):
                fee,gain=x['lotQuote']
                note=f'按钮 {fee:,}   ·   距上限还有 {gain:,} 币'
            self.txt(17,94,reason,14,YELLOW if selected or x.get('lotPriority') else WHITE,'bold',277)
            self.txt(17,114,note,12,AQUA,'bold',277)
            return
        if phase=='bid' and 'cap' in x:
            self.tag('暂估上限' if x.get('samplingWarning') else '出价上限')
            self.txt(119,58,wan(x['cap']) if x['cap'] else ('建议停手' if x.get('bidEdge') or x.get('bidPreference') or x.get('heldRaise') else '低于起拍价'),32,YELLOW,'bold',175,'l',True,.5,True)
            self.txt(17,89,'现价 '+wan(x.get('currentPrice')),15,WHITE,'bold',135)
            self.txt(294,89,'回本 '+pct(x.get('currentCover')),16,AQUA,'bold',134,'r')
            if x.get("samplingWarning") and not x.get("subsetNote"):
                self.txt(17,112,x["samplingWarning"],12,YELLOW,"bold",276)
            elif show_bid_goal(x):
                self.txt(17,112,(x.get('bidPreference') or {}).get('label','长期收益优先'),12,ASH)
                progress=x.get('progress')
                if progress:
                    state='采样稳定' if progress.get('stable') else '采样中'
                    self.txt(294,112,state,12,ASH,'bold',110,'r')
            else:
                self.txt(17,112,x.get('subsetNote') or reason,12,ASH,'bold',276)
            return
        elif mode=='done' and rc.get('value') is not None:
            self.tag('本局结算')
            self.txt(115,58,'货值 '+wan(rc['value']),21,WHITE,'bold',180,'l',True,.5,True)
            reason='获拍者花费 '+cash(rc.get('cost'))+' 币'
            note=x.get('stockSummary') or {True:'我方获拍',False:'他人获拍'}.get(rc.get('won'),'归属待核对')+'   ·   等待下一局'
        elif mode=='done' and x.get('valueOnly'):
            item=x['valueOnly']
            self.tag('结算复核')
            self.txt(115,58,'货值 '+wan(item['value']),21,WHITE,'bold',180,'l',True,.5,True)
            reason=('获拍者花费推算 '+cash(item['cost'])+' 币' if item.get('costSource')=='animation'
                else '费用低于终拍价 · 已剔除' if item.get('reason')=='below_bid' else '盈亏未能核实')
            note=x.get('stockSummary') or '仅货值用于校准'
        elif x.get('informationOnly') and selected:
            self.tag('选卡参考')
            self.txt(119,58,'第 '+str(selected['slot'])+' 张',24,YELLOW,'bold',115,'l',True,.5,True)
            reason=selected['name']+' · '+cash(selected['fee'])+' 币'
        elif mode=='go' and selected:
            self.tag('选购线索' if phase=='buy' else '竞拍线索')
            self.txt(119,58,'第 '+str(x['slot'])+' 张',24,YELLOW,'bold',115,'l',True,.5,True)
            for i in range(3):
                self.rect(248+i*17,51,261+i*17,68,YELLOW if i+1==x['slot'] else '#515154',2)
            reason=selected['name']+'   ·   现价 '+cash(selected.get('fee'))
            if phase=='lot' and x.get('lotOffer'):
                reason='本次出 '+cash(x['lotOffer'])+' 币  ·  最高 '+cash(x['lotLimit'])+' 币'
            note=(selected.get('priceLabel') or '参考上限 '+cash(selected.get('budget')))+'    ·    '+(selected.get('why') or '')
            if selected.get('estimateRange'):
                lo,hi=selected['estimateRange']
                note=f"净增 {selected['gain']:+,} · 估值约 {lo:,}–{hi:,}"
            if phase=='lot' and x.get('lotOffer'):note=selected['name']+' · 已领拍勿加'
            if x.get('subsetNote'):note=x['subsetNote']
        elif mode=='go' and rush.get('take'):
            self.tag('可考虑抢拍',YELLOW,98)
            self.txt(128,59,'费用 '+wan(rush['fee']),22,YELLOW,'bold',165,'l',True,.5,True)
            timing=rush.get('hourly')
            reason=(f"单局差 {rush['delta']/10000:+.2f} 万 · 时间价值 {timing['timeValue']/10000:.2f} 万"
                    if timing else '相对等待预计 '+signed(rush.get('delta'))+' 币')
        else:
            color=YELLOW if mode in ('go','read','done') else RED if mode=='stop' or title=='停手' else WHITE
            self.stripe(16,48,2,color,21)
            self.txt(38,58,title,22 if len(title)<=12 else 17,color,'bold',257,'l',True,.5,True)
            if mode=='pass' and cards and not x.get('partial'):
                best=max((c for c in cards if c.get('gain') is not None),key=lambda c:c['gain'],default=None)
                if best:reason='第 '+str(best['slot'])+' 张  ·  现价 '+cash(best.get('fee'))+'  ·  '+(best.get('priceLabel') or '上限 '+cash(best.get('budget')))
        update=x.get('clueUpdate') or {}
        if update and phase!='bid' and mode!='go' and not x.get('partial') and not x.get('rushWait') and not x.get('subsetNote') and not x.get('gridNote'):
            if update.get('fresh') or not update.get('applied'):
                note=update['text']
        if (x.get("receipts") and phase in ("buy","lot","pub")
            and not rush.get("take") and not x.get("subsetNote") and not x.get("gridNote")
            and not x.get("reveal") and (x.get("lastFact") or {}).get("source")!=phase):
            note=next((label for label in reversed(x['receipts']) if label.startswith('R')),x['receipts'][-1])
        if x.get('informationOnly') and selected:note=selected['why']+' · 收益未定'
        if x.get('transition') and not x.get('cellPrice'):
            batches=(x.get('progress') or {}).get('batches',0)
            note=(f'图中已合并 {batches} 批 · 有效样本 {x.get("ess",0):,}' if batches
                  else '当前为初算 · 等待首批合并')
        self.txt(17,87,reason,13.5,WHITE,'bold',279)
        if x.get('allowZero') or x.get('feeSource')=='confirmed_zero':
            self.button(14,99,178,'zero','撤销手动确认' if x.get('feeSource')=='confirmed_zero' else '确认本局投入为 0 币','tick',True,23)
        elif note:
            self.txt(17,112,note,12.5,RED if x.get('subsetNote') else AQUA if x.get('rare') else ASH,'bold',279)
    def board(self,x,large=False):
        left,top,step=ZOOM if large else THUMB
        right,bottom=left+12*step,top+10*step
        self.buttons.append((left,top,right-left,bottom-top,'map'))
        self.rect(left-2,top-2,right+2,bottom+2,YELLOW if self.hover=='map' else '#42444b',4)
        self.rect(left-1,top-1,right+1,bottom+1,BLACK,3)
        for j in range(10):
            for i in range(12):
                u,v=left+i*step,top+j*step
                self.rect(u+.5,v+.5,u+step-.5,v+step-.5,'#27292e',1)
        focus=x.get('mapCell')
        selected=None
        items=x.get('identified',())
        locked={(t.get('x'),t.get('y'),t.get('w'),t.get('h')):t for t in items}
        for i,j,w,h,grade,cat,region in x.get('uiBoard',()):
            width,height=w or 1,h or 1
            if i<0 or j<0 or i+width>12 or j+height>10:continue
            pin=locked.get((i,j,w,h))
            active=focus and i<=focus[0]<i+width and j<=focus[1]<j+height
            if active:selected=(i,j,w,h,grade,cat,region,pin)
            l,t=left+i*step+.5,top+j*step+.5
            r,b=l+width*step-1,t+height*step-1
            color=MAP_COLORS.get(grade,ASH)
            if not w or region:
                self.rect(l,t,r,b,'#15171b',1.5)
                for y in (t,b-1):
                    for a in range(round(l),round(r),4):
                        self.rect(a,y,min(r,a+2.5),y+1,color)
                for z in (l,r-1):
                    for a in range(round(t),round(b),4):
                        self.rect(z,a,z+1,min(b,a+2.5),color)
                ink=color
            else:
                self.rect(l,t,r,b,WHITE if active else color,1.5)
                ink=BLACK
            if large or (width>1 and height>1):
                self.txt((l+r)/2,(t+b)/2,grade or '?',10 if large else 8.5,ink,'bold',step*width-2,'c')
            if pin or cat:
                radius=1.9 if large else 1.15
                self.dot(r-radius-1,t+radius+1,radius+.6,BLACK)
                self.dot(r-radius-1,t+radius+1,radius,WHITE if pin else '#a2a7b0')
        if not large:return
        rows=x.get('uiBoard',())
        self.txt(218,151,'已确认格盘' if not x.get('gridRetained') else '保留上次读数',16,WHITE,'bold',188)
        self.txt(604,151,'点格盘收起',12,YELLOW,'bold',100,'r')
        for n,g in enumerate('CBASZ'):
            l=218+n*76
            self.rect(l,169,l+19,187,MAP_COLORS[g],4)
            self.txt(l+9.5,178,g,12,BLACK,'bold',16,'c')
            group=[a for a in rows if a[4]==g]
            num=sum((a[2] or 1)*(a[3] or 1) for a in group)
            self.txt(l+23,178,str(num)+('+' if any(not a[2] for a in group) else '')+'格',12,WHITE,'bold',51)
        self.rect(218,198,604,198.7,RIM)
        if selected:
            i,j,w,h,grade,cat,region,pin=selected
            label=f'第 {j+1} 行 {i+1} 列   '+((grade+' 级') if grade else '品质未知')
            label+='   '+(f'{w}×{h}' if w else '尺寸待确认')+'   '+(cat or '品类未知')
            detail='区域待分格' if region else '未锁定具体藏品'
            if not w and not region:detail='虚线标出藏品左上角，尺寸未知'
            if pin:detail=pin['name']+'   ·   锁价 '+cash(pin['price'])+' 币'
        elif focus:
            label=f'第 {focus[1]+1} 行 {focus[0]+1} 列   尚未看到藏品'
            detail='暗格表示未知，可能为空或尚未揭示'
        else:
            label='移动鼠标查看每一件的识别结果'
            detail='白点已锁价   ·   灰点已知品类   ·   虚线待确认'
            if items:
                item=items[-1]
                detail='已锁 '+str(len(items))+' 件   '+item['name']+'   '+cash(item['price'])+' 币'
        self.txt(218,216,label,14,WHITE,'bold',385)
        self.txt(218,244,detail,14,AQUA,'bold',385)
        self.txt(218,276,x.get('gridNote') or '仅展示实测信息，推测的藏品见详情页',12.5,ASH,'bold',384)

    def track_median(self, heights, span, fraction, pulse):
        if not 0<=fraction<=1 or pulse<.01:
            return
        pos=fraction*(len(heights)-1)
        i=min(int(pos),len(heights)-2)
        y=103-38*(heights[i]+(pos-i)*(heights[i+1]-heights[i]))/255
        x=325+fraction*span
        # Keep the highlight on the curve, not on the surrounding text.
        size=v(16)
        mask=cursor_light().point(lambda n:round(180*pulse*max(0,1-n/180)**2))
        left,top=v(x)-size//2,v(y)-size//2
        self.im.paste('#fff4c8',(left,top,left+size,top+size),mask)
        self.dot(x,y,1.65*pulse+.35,WHITE)

    def density(self, heights, span, split):
        # Clip both colours against the same masks, with no seam at break-even.
        fill, edge = density_masks(tuple(heights), span)
        left, top = v(324), v(63)
        boundary = round(split*v(span)) + S if split is not None else 0
        for mask, neutral, below, above in (
            (fill, '#786225', '#494b54', '#205852'),
            (edge, YELLOW, ASH, AQUA),
        ):
            if split is None:
                self.im.paste(neutral, (left, top, left+mask.width, top+mask.height), mask)
            else:
                colours = Image.new('RGB', mask.size, above)
                colours.paste(below, (0, 0, max(0, min(mask.width, boundary)), mask.height))
                self.im.paste(colours, (left, top), mask)

    def axis_labels(self, start, end, lo, hi, span):
        """Keep the two quantiles close to their guides without overlapping."""
        px=11.5
        gap=5
        values=(start,lo,hi,end)
        font=face('bold',v(px))
        for decimals in (2,1,0):
            labels=[f'{value/10000:.{decimals}f}'.rstrip('0').rstrip('.')
                    if decimals else f'{value/10000:.0f}' for value in values]
            widths=[math.ceil(font.getlength(label)/S)+1 for label in labels]
            if sum(widths)+3*gap<=span:
                break
        left,a,b,right=widths
        # Work in left-edge coordinates. Endpoints stay pinned even when
        # the two quantiles coincide or nearly touch the viewport limits.
        low=left+gap
        high=span-right-gap-b
        x=max(low,min(span*(lo-start)/(end-start)-a/2,high-gap-a))
        y=min(high,max(span*(hi-start)/(end-start)-b/2,low+a+gap))
        if y-x<a+gap:
            x=(x+y-a-gap)/2
            y=x+a+gap
        self.txt(325,114,labels[0],px,ASH,'bold',left)
        self.txt(325+x+a/2,114,labels[1],px,WHITE,'bold',a,'c')
        self.txt(325+y+b/2,114,labels[2],px,WHITE,'bold',b,'c')
        self.txt(325+span,114,labels[3],px,ASH,'bold',right,'r')

    def graph(self,x,hot=None):
        if x.get('freeRooms'):
            self.txt(326,54,'点选本局场次，开始整箱估值',15,YELLOW,'bold',288)
            for i,name in enumerate(x['freeRooms']):
                self.button(325+98*i,70,91,('freeRoom',name),name,h=28)
            self.txt(326,112,'未选择时，第二轮自动核对抢拍费',12,ASH,'bold',292)
            return
        hist=x.get('hist');q=x.get('q');risk=x.get('risk')
        span=chart_span(x)
        mapped=span==184
        if x.get('uiBoard') and x.get('phase')!='bid':self.board(x)
        preview=x.get('previewValue')
        proof=x.get('catalogueSupport')
        pending=x.get('_previous')
        if proof and not q and proof.get("preview") and not proof.get("conflict"):
            ref = proof["preview"]
            self.txt(325,54,"筛选旧样本 · 仅参考",13,YELLOW,"bold",182)
            self.txt(325,82,"中位 "+wan(ref["values"][2]),19,WHITE,"bold",182)
            self.txt(325,110,"已知下限 "+median_label(proof["floor"]),12,ASH,"bold",182)
            return
        if proof and not q and (proof.get('conflict') or (not pending and (proof.get('groups') or not preview))):
            if proof.get('conflict'):
                self.txt(325,72,'请复核线索',17,YELLOW,'bold',180)
                self.txt(325,102,'读数与图鉴不相容',13,ASH,'bold',180)
                return
            self.txt(325,54,'正在补算 · 已知下限' if x.get('refining') else '按已读线索 · 货值下限',13,YELLOW,'bold',182)
            self.txt(325,82,'≥ '+median_label(proof['floor']),20,WHITE,'bold',182)
            count=proof.get('examples',0)
            label=(str(count)+' 个可行样例 · 非报价') if count else '概率未定 · 非报价'
            if x.get('refining'):label='核验摆法中 · 暂不报价'
            self.txt(325,110,label,12,ASH,'bold',182)
            return
        if pending:
            # Only this graph can access the last curve. Never revive its bid,
            # risk, tooltips or board contents while the new reading is pending.
            hist,q,had_board=pending
            mapped=mapped or had_board or "below" in hist
            span=184 if mapped else 290
            hot=risk=None
        if preview and not q and x.get('mode') not in ('done','stop'):
            lo,_,mid,hi=preview['values']
            self.txt(325,54,preview['label']+' · 仅参考',13,YELLOW,'bold',181)
            self.txt(325,82,'中位 '+wan(mid),19,WHITE,'bold',181)
            self.txt(325,110,'80% '+wan(lo)+'–'+wan(hi),12,ASH,'bold',181)
            return
        if mapped and (not hist or not q or not hist.get('mass')):
            self.txt(325,56,'整箱货值',14,WHITE,'bold',175)
            self.txt(325,84,'正在补算货值' if x.get('refining') else '估值待核对',16,ASH,'bold',175)
            self.txt(325,112,'点击右侧格盘查看识别',12,AQUA,'bold',175)
            return
        if not hist or not q or not hist.get('mass'):
            rc=x.get('receipt') or {}
            partial=x.get('valueOnly') or {}
            if x.get('mode')=='done' and partial.get('estimatedNet') is not None:
                n=partial['estimatedNet']
                self.txt(328,53,'获拍者盈亏 · 推算',14,YELLOW,'bold',245)
                self.txt(328,83,signed(n),30,tone(n),'num',234,'l',False,.5,True)
                self.txt(328,111,str(partial['costChecks'])+' 组动画读数吻合 · 未核实最终盈亏',12.5,ASH,'bold',278)
            elif x.get('mode')=='done' and rc.get('winnerNet') is not None:
                n=rc['winnerNet']
                self.txt(328,53,'我方净收益' if rc.get('won') is True else '获拍者净收益',14,WHITE,'bold',220,'l',True)
                self.txt(328,83,signed(n),30,tone(n),'num',234,'l',False,.5,True)
                self.txt(328,111,'货值减去获拍者总花费',12.5,ASH)
                self.stripe(569,82,5,tone(n),21)
            else:
                self.txt(329,55,'整箱货值',15,WHITE,'bold',164,'l',True,.5)
                self.stripe(570,50,5,'#636367')
                self.txt(329,84,'正在补算货值' if x.get('refining') else '等待可靠读数' if x.get('phase') else '等待拍卖画面',16,ASH,'bold',275)
                self.txt(329,111,'已读到线索，正在增加样本' if x.get('refining') else '线索读稳后显示概率分布' if x.get('phase') else '可拖动面板，右键打开设置',12,ASH)
            return
        mass=hist['mass'];n=len(mass);peak=max(mass) or 1
        start,step=hist['start'],hist['step'];lo,_,med,hi=q
        tail=hist.get('tail')
        fixed=hist.get('fixed') or bool(tail)
        side=fixed and (x.get('phase')=='bid' or not x.get('uiBoard'))
        if side:
            self.txt(525,51,'中间 80%',11,ASH,'bold',90)
            self.txt(525,74,wan(lo),13,WHITE,'bold',90)
            self.txt(525,94,'至 '+wan(hi),13,WHITE,'bold',90)
            if risk and x.get('phase')=='bid':
                self.txt(525,114,'回本 '+pct(risk.get('cover')),11,AQUA,'bold',90)
        cut=(risk or {}).get('threshold')
        progress=x.get("progress")
        stage="中位"
        if progress:
            stage=("稳定" if progress.get("stable") else "更新" if progress.get("batches")
                   else "筛选" if progress.get("reused") else "初算")
        floor=(proof or {}).get('floor') if pending else None
        if floor:
            self.txt(325,51,'旧图仅参考',12,YELLOW,'bold',66)
            self.txt(325+span,51,'新下限 '+median_label(floor),12,WHITE,'bold',span-70,'r')
        elif x.get('phase')=='bid' and not pending and not (x.get('cellPrice') or {}).get('exact'):
            self.txt(325,51,'货值中位数',12,ASH,'bold',61)
            amount=median_label(med)
            self.txt(392,51,amount,14 if len(amount)>8 else 16,WHITE,'bold',73,'l',True,.5)
        else:
            self.txt(325,51,'旧值' if pending else '货值' if (x.get('cellPrice')or{}).get('exact') else stage,12.5,ASH)
            self.txt(356,51,median_label(med),14 if mapped else 16,WHITE,'bold',83 if mapped else 109,'l',True,.5)
        if pending:
            if not floor:self.txt(325+span,51,'仅参考',11.5,YELLOW,'bold',65,'r')
        elif mapped and not (fixed and x.get('phase')=='bid'):
            extra=('回本 '+pct(risk.get('cover'))) if risk else ('已读 '+str(len(x.get('uiBoard') or [])))
            if progress and not risk and progress.get("batches"):
                extra=str(progress["batches"])+" 批"
            if '_delta' not in x:
                self.txt(510,51,extra,11.5,AQUA,'bold',70,'r')
        elif not mapped and risk:
            self.txt(612,51,'回本概率  '+pct(risk.get('cover')),13,AQUA if risk.get('cover',0)>=.5 else YELLOW,'bold',142,'r')
        elif not mapped and '_delta' not in x:self.txt(612,51,'80%   '+wan(lo)+' – '+wan(hi),12.5,ASH,'bold',143,'r')
        if '_delta' in x and not pending and not risk and hot is None:
            delta=x['_delta']
            label=('+' if delta>0 else '')+wan(delta) if delta else '持平'
            width=43 if fixed and x.get('phase')=='bid' else 70 if mapped else 115
            self.txt(510 if mapped else 612,51,label,11.5,'#a8daff','bold',width,'r')
        axis=hist
        if '_axis' in x:
            axis,(lo,_,med,hi)=x['_axis']
            start,step=axis['start'],axis['step']
        def fraction(price):
            return chart_fraction(axis,price)
        active=min(n-1,int(n*hot)) if hot is not None else -1
        if tail:
            edge=325+span*fraction(tail[0])
            self.rect(edge,63,325+span,104,'#21242a')
            for y in range(64,104,5):self.rect(edge,y,edge+1,y+2,'#737a87')
        if hist.get('density') or 'point' in hist:
            if active>=0:
                self.rect(325+span*active/n,62,325+span*(active+1)/n,104,'#505054',2)
            if 'point' in hist:
                at=325+span*fraction(hist['point'])
                self.rect(at-2,66,at+2,104,AQUA if cut is None or hist['point']>=cut else ASH)
            else:
                motion=x.get('_motion')
                self.density(motion[0] if motion else hist['density'],span,None if cut is None else fraction(cut))
                if motion and motion[2]:
                    _,ghost,alpha=motion
                    prior,edge=density_masks(ghost,span)
                    left,top=v(324),v(63)
                    # A cool outline plus a very light veil only where heights changed.
                    current=density_masks(tuple(motion[0]),span)[0]
                    diff=ImageChops.difference(prior,current)
                    mask=ImageChops.lighter(edge,diff.point(lambda value:value//4))
                    mask=mask.point(lambda value:round(value*alpha/255))
                    self.im.paste('#b0caff',(left,top,left+edge.width,top+edge.height),mask)
        else:
            # Archived rounds before v57 have only interval masses.
            for j,prob in enumerate(mass):
                x1=325+span*j/n+1;x2=325+span*(j+1)/n-1
                if j==active:self.rect(x1-1,62,x2+1,104,'#505054',2)
                if not prob:continue
                price=start+step*j
                c=('#fff16a','#ffa917') if cut is None else ('#71f5d2','#249f92') if price>=cut else ('#afb2be','#62636e') if price+step<=cut else ('#ffe887','#dd9427')
                h=max(2,40*prob/peak)
                self.rect(x1,104-h,x2,104,WHITE if j==active else c,min(2,h/2))
                if h>10:self.rect(x1+1,105-h,x2-1,106-h,'#ffffff')
        if lo < hi and 'point' not in hist:
            # Draw the central interval first so median and cost win exact ties.
            for bound in (lo,hi):
                if 0 <= fraction(bound) <= 1:
                    at=325+span*fraction(bound)
                    self.rect(at-.5,66,at+.5,104,'#bcc5d1')
        for pos,col in ((med,WHITE),(cut,YELLOW)):
            if pos is None or not 0<=fraction(pos)<=1:continue
            at=325+span*fraction(pos)
            if col==WHITE:
                for i in range(65,104,6):self.rect(at-1,i,at+1,i+3,col)
            else:self.rect(at-1,64,at+1,105,col)
            self.poly([(at-4,60),(at+4,60),(at,65)],col)
        if x.get('_cursor') and hist.get('density'):
            price,pulse=x['_cursor']
            self.track_median(x['_motion'][0],span,fraction(price),pulse)
        if fixed:
            # These tick values never move with the percentile guides.
            end=tail[0] if tail else start+step*n
            ticks=hist.get('ticks') or [start+(end-start)*i/4 for i in range(5)]
            for price in ticks:
                align='l' if price==start else 'r' if price==end and not tail else 'c'
                self.txt(325+span*fraction(price),114,f'{price/10000:g}',11.5,ASH,'bold',32,align)
            if tail:self.txt(325+span,114,'压缩',10,'#a8daff','bold',22,'r')
        else:
            self.axis_labels(start,start+step*n,lo,hi,span)
        if active>=0:
            # Keep the readout inside the plot, away from the hovered bin.
            a,b=chart_edge(hist,active),chart_edge(hist,active+1)
            interval='≥ '+wan(a) if b is None else wan(a)+'–'+wan(b)
            tip=interval+'  '+pct(mass[active])
            if not mapped:
                tip+='  累计 '+pct(min(1,hist.get('below',0)+sum(mass[:active+1])))
            width=min(span-6,math.ceil(face('bold',v(11)).getlength(tip)/S)+12)
            x0=325+(span-width-2 if hot<.5 else 2)
            self.rect(x0,64,x0+width,82,'#101114',4)
            self.txt(x0+width/2,73,tip,11,WHITE,'bold',width-6,'c')

    def expanded(self,x,note):
        if x.get('phase')=='bid' and x.get('q'):
            if show_bid_goal(x) and (x.get('bidPreference') or x.get('positionCalibration') or x.get('bidEdge') or x.get('rushSignal')):
                self.txt(17,148,x.get('reason'),13,ASH,'bold',598)
            if x.get('currentPrice') and x.get('rivalJump') and not x.get('archived'):
                self.txt(17,255,'若下一笔由对手加价',13,ASH)
                for j,(label,prob) in enumerate(zip(('加 1 档','加 2 档','加 3 档及以上'),x['rivalJump'])):
                    left=17+j*203
                    self.txt(left,279,label,14,WHITE)
                    self.txt(left+180,279,pct(prob),17,AQUA,'bold',92,'r')
            for j,(label,val) in enumerate(zip(('下界  P10','货值中位数  P50','上界  P90'),(x['q'][0],x['q'][2],x['q'][3]))):
                l=14+j*203
                self.well(l,165,l+198,234,7)
                self.txt(l+12,181,label,12,ASH)
                self.txt(l+12,212,median_label(val),21,YELLOW if j==1 else WHITE,'bold',175,'l',True,.5)
            return
        g=x.get('packing') or {};z=x.get('rush')
        line=x.get('skill') or x.get('reason') or '等待本局线索'
        if x.get('skill') and x.get('space') is not None:line+='  ·  未定 '+str(x['space'])+' 格'
        if x.get('identified'):
            item=x['identified'][-1]
            line='已锁 '+str(len(x['identified']))+' 件   '+item['name']+' '+cash(item['price'])+'    ·    '+line
        if x.get('minGapItems'):
            line+=' · 填满内洞至少 '+str(x['minGapItems'])+' 件'
        update=x.get('clueUpdate')
        if x.get('receipts') and x.get('phase')=='buy' and not x.get('reveal') and not x.get('readOnly'):
            line='最近线索  '+next((label for label in reversed(x['receipts']) if label.startswith('R')),x['receipts'][-1])
        elif update:
            line='R'+str(update['round'])+' '+update['source']+' · '+update['text']
            if not update.get('fresh'):line='上次记录 · '+line
        progress=x.get("progress") or {}
        if progress.get("batches") and x.get("q"):
            q=x["q"]
            line=f"{progress['batches']} 批 · 中位 {wan(q[2])} · 80% 宽 {wan(q[3]-q[0])}    "+line
        self.txt(17,145,line,13,WHITE,'bold',446)
        paid='已投入  '+cash(x.get('spent'))
        if x.get('entryFee'):paid='入场 '+wan(x['entryFee'])+' + '+cash(x.get('spent'))
        self.txt(613,145,paid,13,YELLOW,'bold',142,'r')
        cards=x.get('cards') or []
        chosen=next((c for c in cards if c.get('slot')==(x.get('slot') or x.get('lotPriority'))),None)
        if z:
            names={'now':'现在抢','third':'第三轮抢','wait':'不主动抢'}
            trials=[(names[k],j['net']) for k,j in z['plans'].items()]
            a='现在抢相对等待 '+signed(z['delta'])+' 币　·　对手变化 '+signed(z['range'][0])+' 至 '+signed(z['range'][1])
            b='抢拍费 '+cash(z['fee'])+' 币　·　'+('两种选择接近' if z.get('close') else z.get('label',''))
            if z.get('hourly'):
                timing=z['hourly']
                a=f"现在抢相对{names[timing['alternative']]} · 单局差 {z['delta']/10000:+.2f} 万 · 省约 {timing['secondsSaved']:.0f} 秒"
                b=f"每小时 {timing['hourlyRate']/10000:.1f} 万 · 时间折合 {timing['timeValue']/10000:.2f} 万 · 计时后 {timing['scoreDelta']/10000:+.2f} 万"
        else:
            trials=[]
            a='   ·   '.join((x.get('receipts') or x.get('facts') or [])[-2:]) or (update or {}).get('text') or '暂无已确认的线索'
            if cards and chosen is not None and not x.get('limitPanel'):
                c=chosen
                a=c['name']+'   ·   模拟净增 '+signed(c.get('gain'))+' 币'
                precision=c.get('precision')
                if precision:a+=('    单件信号误差 ' if precision.get('oneItem') else '    估值误差 ')+wan(precision['before'])+' → '+wan(precision['after'])
            b=('内部 '+str(g['inner'])+' 格    尾部 '+str(g['tail'])+' 格    预计空置 '+str(g['meanEmpty'])+' 格') if g else (x.get('reason') or '在详情中查看已保存的对局')
        if cards and not z:
            if chosen and x.get('limitPanel'):
                a=chosen['name']+'   ·   '+chosen.get('why','')
            b='第 1 至 3 张对应游戏内从上到下的顺序'
            if x.get('receipts'):b='最近线索    '+x['receipts'][-1]
            if x.get('tailCalibration'):
                order=x['tailCalibration']
                b='末尾 '+str(order['tail'])+' 格出现新 A 约 '+pct(order['probability'])+' · 参考此前 '+str(order['n'])+' 局'
        if cards:
            for j,c in enumerate(cards[:3]):
                left=14+j*203;on=c['slot'] in (x.get('slot'),x.get('lotPriority'),x.get('lotPending')) or c['slot'] in x.get('buyOptions',())
                self.rect(left,165,left+198,234,YELLOW if on else '#444448',7)
                self.rect(left+1.5,166.5,left+196.5,232.5,('#383532','#1c1916') if on else ('#303033','#19191c'),6)
                self.dot(left+15,179,9,YELLOW if on else '#101012')
                self.txt(left+15,179,str(c['slot']),13,BLACK if on else WHITE,'num',16,'c')
                self.txt(left+30,179,c['name'],13.5,YELLOW if on else WHITE,'bold',160)
                label=c.get("priceLabel") or "上限 "+cash(c.get("budget"))
                if not x.get("limitPanel"):label='现价 '+cash(c.get('fee'))+'   '+label
                self.txt(left+7,199,label,12.5,WHITE,'bold',184)
                caps=c.get('batchCaps')
                detail=c.get('why') or '核对中'
                if c.get('estimateRange'):
                    lo,hi=c['estimateRange']
                    detail=f"{c['samples']}批 {'约' if c.get('valueStable') else '暂估'}{lo:,}–{hi:,}"
                elif caps and len(set(caps))>1:
                    detail=f'{len(caps)} 批上限 {min(caps):,}–{max(caps):,} 币'
                self.txt(left+7,220,detail,12,ASH,'body',184)
        elif trials:
            for j,(label,net) in enumerate(trials):
                width=608/len(trials);l=14+j*width
                self.well(l,165,l+width-4,234,7,('#333336','#18181a'))
                self.txt(l+12,181,label+('预计净收益' if label!='相对增益' else ''),12.5,ASH)
                self.txt(l+11,211,signed(net),23,tone(net),'num',width-26,'l',False,.5,True)
        else:
            hist=x.get('hist') or {};q=x.get('q')
            if q:
                for j,(label,val) in enumerate([('下界  P10',q[0]),('中位  P50',q[2]),('上界  P90',q[3])]):
                    l=14+j*203;self.well(l,165,l+198,234,7)
                    self.txt(l+12,181,label,12,ASH)
                    self.txt(l+12,212,median_label(val),21,YELLOW if j==1 else WHITE,'bold',175,'l',True,.5)
            else:
                self.txt(19,183,'本局记录',15,YELLOW,'bold',198,'l',True,.5)
                self.txt(19,213,'可在详情中选择已保存的对局，查看当时的估值和建议。',13,WHITE,'bold',586)
        advance=x.get('continuation')
        if advance and x.get('phase') in ('buy','lot','pub') and not (z and z.get('hourly')):
            source='自动' if advance['auto'] else '手动'
            b=f"{source} · 二进三 {pct(advance['p23'])}   三进四 {pct(advance['p34'])}"
            if x.get('round') in (1,2):b+='   二进四 '+pct(advance['both'])
            if z:b+='   抢拍费 '+cash(z['fee'])
        if update and not z and update.get('before'):
            if not chosen:
                a='   ·   '.join(update.get('matches') or []) or x.get('skill') or a
            old,new=update['before'],update['after']
            b=f"中位 {wan(old[2])} → {wan(new[2])}   80% 区间 {wan(old[0])}–{wan(old[3])} → {wan(new[0])}–{wan(new[3])}"
        self.txt(18,256,a,13.5,WHITE,'bold',595)
        self.txt(18,281,b,13,ASH,'bold',595)
    def settings(self,prefs,active,opponent,vision=None,manual=False):
        if not manual:
            from sampling_panel import settings
            return settings(self,prefs,vision,manual=True)
        rows=[('小窗不透明度','alpha',[(75,'75%'),(90,'90%'),(100,'100%')]),
              ('角色识别','role',[('auto','自动'),('miyabi','星见雅'),('general','通用')]),
              ('下一轮概率','reach',[('auto','自动'),('50','50%'),('80','80%'),('95','95%')])]
        if active:rows.append(('对手有蕾米埃尔','opponent',[(None,'未确认'),(True,'有'),(False,'没有')]))
        for j,(label,k,items) in enumerate(rows):
            y=136+31*j
            self.txt(19,y+12,label,13,WHITE,'bold',179)
            for i,(val,txt) in enumerate(items):
                width=396/len(items)
                self.button(219+width*i,y,width-6,('choose',k,val),txt,'',val==(opponent if k=='opponent' else prefs[k]),25)
        self.button(16,263,158,'clear','清空本局并重新识别','',False,27,True)
        self.button(408,263,105,'diagnose','导出诊断','',False,27)
        self.button(520,263,95,'prefs','完成','tick',True,27)
        self.button(213,263,146,'sampling_options','返回采样设置','',False,27)

def packing_label(g):
    if not g or 'knownA' not in g:return ''
    if g.get('minRare') and g.get('orderedWeight'):
        return f"内{g['inner']}格 · A共{g['knownA']}格 · 顺排推测S+ ≥{g['minRare']}格"
    return f"内{g['inner']}格 · A共{g['knownA']}格 · 尾{g['tail']}格"

def grade_line(x):
    s=x.get('skill')
    if not s:return ''
    counts='  '.join(part.split('件')[0].replace(' ','') for part in s.split(' · '))
    gap=x.get('scanGap')
    if gap and gap.get('blocks'):
        return f"内部{gap['inner']}格 · 推测 S≥2件 {pct(gap['multiS'])} · 尾{gap['tail']}格"
    if gap:counts+=f"  内{gap['inner']} 尾{gap['tail']}格"
    elif x.get('tail'):counts+='  尾'+str(x['tail'])+'格'
    elif x.get('packing'):counts+='  内'+str(x['packing']['inner'])+'格'
    h=x.get('highestGrade')
    if h:counts+='  '+('最高'+x['gradeFact'] if x.get('gradeFact') else 'S+ '+pct(h['S']+h['Z']))
    return counts

def evidence(x):
    parts=[t.get('q','')+' '+(str(t['w'])+'×'+str(t['h']) if t.get('w') else '')+' '+(t.get('c')or'') for t in x.get('rare',[])]
    if x.get('reveal'):
        r=x['reveal']
        parts.append(f"新增 {len(r['items'])}/{r['expected']} 件" if r['expected'] else f"新增 {len(r['items'])} 件")
        parts.extend(str(t.get('c')) for t in r['items'] if t.get('c') and t.get('q') not in ('S','Z'))
    if x.get('anchors'):
        t=x['anchors'][-1]
        parts.insert(0,f"虚线 · {t['c']} · {t['y']+1}行{t['x']+1}列 · 尺寸未知")
    if x.get('earlyFinal'):parts.insert(0,'提前终拍 · 按已揭示品质估值')
    if x.get('tail') and x.get('highestGrade'):
        a=x['highestGrade']
        parts.insert(0,'仅尾部 '+str(x['tail'])+' 格未明 · 估计 S 及以上 '+pct(a['S']+a['Z']))
    if x.get('initiator'):
        z=x['initiator'];parts.insert(0,'疑似抢拍 '+str(z['seat'])+'P '+(z.get('hero') or ''))
    if x.get('regions'):parts.append('分格估算')
    if x.get('skill'):parts.append(x['skill'])
    return ' · '.join(parts)


def secondary(x):
    title=x.get("title","");phase=x.get("phase");reason=x.get("reason","")
    sub=evidence(x)
    fact=x.get('lastFact')
    if fact and fact['label'] not in title and not (x.get('rare') or x.get('reveal') or x.get('anchors') or x.get('earlyFinal') or x.get('initiator') or x.get('tail')):
        sub=('已计入 ' if fact['applied'] else '已记录 ')+fact['label']+' '+fact['value']
    if x.get('rush'):
        z=x['rush']
        sub=f"{z['label']} · 抢拍费 {wan(z['fee'])} · 差 {z['delta']/10000:+.2f}万"
    elif x.get('rushWait'):sub=x['rushWait']
    elif x.get('packing') and not x.get('anchors') and not x.get('earlyFinal'):
        g=x['packing'];sub=f"内部 {g['inner']} 格 · 预计 A {g['meanA']} 格 · 尾部 {g['tail']} 格"
    if phase=='pub' and fact and fact.get('source')=='buy' and fact.get('round')==x.get('round') and not (x.get('rush') or {}).get('take'):
        sub='已购 · '+fact['label']+' '+fact['value']+('' if fact['applied'] else ' · 待核对')
    if x.get('skill') and not (x.get('rare') or x.get('anchors') or x.get('reveal')):sub=grade_line(x)
    if x.get('packing') and not (x.get('partial') or x.get('subsetNote') or x.get('anchors')):
        sub=packing_label(x['packing']) or sub
    z=x.get('rush')
    if z and z.get('close') and not x.get('partial'):
        sub=f"抢拍与等待接近 · 现在抢 {z['delta']:+,} 币"
    if z and z.get('hourly') and not (x.get('partial') or x.get('subsetNote') or x.get('anchors')):
        timing=z['hourly']
        verdict='两种选择接近' if z.get('close') else '取决于对手跟价' if z.get('sensitive') else z['label']
        label='' if z.get('take') and verdict==z['label'] else verdict+' · '
        sub=f"{label}现在抢省约 {timing['secondsSaved']:.0f} 秒 · 计时后 {timing['scoreDelta']/10000:+.2f} 万"
    if x.get('layoutApproximation'):sub+=' · 分组近似'
    elif x.get('gridNote'):sub+=' · 标记待核'
    if phase=='pub' and fact and fact.get('source')=='buy' and fact.get('round')==x.get('round'):
        sub='已购 · '+fact['label']+' '+fact['value']
    if x.get('partialPrices'):
        sub=x.get('reason','')
    elif x.get('partial') and x.get('cards'):
        sub='  '.join(str(c['slot'])+'号 '+cash(c['fee']) for c in x['cards'])
    if not sub and x.get('cards') and all(c.get('gain') is not None for c in x['cards']):
        c=max(x['cards'],key=lambda c:c['gain'])
        sub=f"第 {c['slot']} 张{c.get('priceLabel','')} · 现价 {cash(c['fee'])} 币"
    if not sub and x.get('spent') is not None:sub=f"已投入 {cash(x['spent'])} 币"
    if x.get('partial') and not x.get('cards'):sub='核对中，暂不操作'
    if x.get('unpricedArt'):
        sub='图标候选 '+x['unpricedArt'][-1]['name']+' · 暂未计价'
    if x.get('subsetNote'):
        sub=x['subsetNote']
    return sub

def paint(x,scale=1,expanded=False,paused=False,updating=False,hot=None,over=None,settings=None,compact=None):
    x=display_fields(chart_view(x))
    ui=HUD(compact is not None,expanded,over)
    if compact is not None:
        ui.standby(compact,paused)
    else:
        ui.header(x,paused,updating,settings is not None)
        sub=secondary(x)
        ui.action(x,sub)
        ui.graph(x,hot)
        if settings is not None:ui.settings(*settings)
        elif expanded and x.get('phase')!='bid' and x.get('mapZoom') and x.get('uiBoard'):ui.board(x,True)
        elif expanded:ui.expanded(x,sub)
    return ui.finish(scale),ui.buttons
