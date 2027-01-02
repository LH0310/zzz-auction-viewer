"""Desktop session boundaries, layout and stale-view checks. Independent of Win32."""
import json,time,threading
import numpy as np
from journal import Journal
from diagnostics import Diagnostics
from adaptive import preferences

def belongs(title,cls,exe):
    # Ignore similarly named browser pages, launchers, overlays and recorders.
    if cls!='UnityWndClass':return False
    name=''.join(title.lower().split())
    allowed=('绝区零','絕區零','zenlesszonezero','ゼンレスゾーンゼロ','젠레스존제로')
    if name not in allowed:return False
    return exe is None or exe.lower() in ('zenlesszonezero.exe','zenlesszonezerogame.exe','juequling.exe','绝区零.exe')

def still_in_view(front,target,overlay,reviewing,minimized,was_visible,last_press,now):
    if minimized:return False
    if reviewing or front in (target,overlay):return True
    # Windows can briefly report no foreground during a mouse activation.
    # Never extend visibility over an actual switch to another application.
    return bool(not front and was_visible and last_press is not None and 0<=now-last_press<.4)

def position(client,work,expanded=False):
    """Use a free margin, otherwise centre the header above the item grid."""
    l,t,r,b=client;wl,wt,wr,wb=work
    w=r-l;h=b-t
    # Coordinates and dimensions are physical pixels, including per-monitor scaling.
    scale=max(.88,min(1.85,h/1070,(wr-wl-16)/632))
    W=round(632*scale);H=round((304 if expanded else 132)*scale)
    gap=max(5,round(scale*7))
    choices=[(r+gap,b-H),(l-W-gap,b-H),(l,b+gap),(l,t-H-gap)]
    margin=next(((x,y) for x,y in choices if x>=wl and y>=wt and x+W<=wr and y+H<=wb),None)
    if margin:
        x,y=margin
    else:
        # Normalised 852x480 canvas. Portrait ends at x=99, board starts
        # at y=105. Reserve the right column for cards and bid controls.
        scale=max(.50,min(scale,w*386/852/632,h*92/480/132))
        W=round(632*scale);H=round((304 if expanded else 132)*scale)
        x=l+round(w*298/852-W/2)
        y=t+max(3,round(h*100/480-132*scale)//2)
    return max(wl,min(x,wr-W)),max(wt,min(y,wb-H)),W,H,scale

def client_region(frame,client):
    """Resolve window borders and DPI before checking for black bars."""
    fw,fh=frame
    x,y,w,h=client
    if min(fw,fh,w,h)<300:raise ValueError('窗口尺寸过小')
    # Some systems deliver the client alone. A uniform scale mismatch must
    # use the whole surface, even when the reported logical client is smaller.
    if (fw,fh)==(w,h) or (x==y==0 and abs(fw*h-fh*w)<=2*(w+h)):
        x,y,w,h=0,0,fw,fh
    else:
        # Reject stale frames during resize before calculating any crop.
        dx,dy=fw-x-w,fh-y-h
        if not (0<=x<=64 and 0<=y<=180 and -2<=dx<=64 and -2<=dy<=64):
            raise ValueError('画面与窗口尺寸不符，正在重新对齐')
        w,h=min(w,fw-x),min(h,fh-y)
    return x,y,w,h


def capture_region(frame,client,pixels):
    """Only crop a centered 16:9 viewport when both expected bars are dark."""
    x,y,w,h=client_region(frame,client)
    if y+h>pixels.shape[0] or x+w>pixels.shape[1]:
        raise ValueError('捕获尺寸变化，正在重新对齐')
    if abs(w-h*16/9)<=4:
        return x,y,w,h,False
    wide=w*9>h*16
    extent=round(h*16/9) if wide else round(w*9/16)
    length=w if wide else h
    pad=(length-extent)//2
    if min(w,h,extent)<300 or pad<1:
        raise ValueError('窗口尺寸过小')
    view=pixels[y:y+h,x:x+w,:3]
    if wide:
        view=view.swapaxes(0,1)
    # Bound work even on ultrawide monitors. Ignore one rasterization pixel
    # at the inner seam and allow sparse cursor/overlay pixels in each bar.
    stride=max(1,view.shape[1]//128)
    for bar in (view[:pad],view[pad+extent:][::-1]):
        sample=bar[:max(1,len(bar)-1):max(1,len(bar)//24),::stride]
        if np.count_nonzero(sample.max(axis=2)>20)>.02*sample.shape[0]*sample.shape[1]:
            raise ValueError('请将游戏设为 16∶9 · 未检测到对称黑边')
    content=view[pad:pad+extent:max(1,extent//32),::stride]
    if np.max(content)<35:
        raise ValueError('请等待拍卖画面 · 画面过暗')
    return (x+pad,y,extent,h,True) if wide else (x,y+pad,w,extent,True)


def grid_aligned(im):
    """Check 30-pixel cell boundaries in both directions on the normalized board."""
    grid=im[105:405,118:478,1].astype(np.int16)
    for axis in (grid,grid.T):
        edges=np.abs(np.diff(axis,axis=1)).mean(axis=0)
        # Fold interior boundaries, excluding the outer frame.
        profile=edges[14:-15].reshape(-1,30).mean(axis=0)
        peak=profile[12:19].max()
        if peak<2 or peak<1.45*np.median(profile) or peak<.8*profile.max():
            break
    else:
        return True
    # Items and reveal animations can obscure interior lines. Require the
    # top and both side rails at their own expected positions instead.
    def rail(strip):
        strength=np.abs(np.diff(strip.astype(np.int16),axis=1)).mean(axis=(0,2))
        return (abs(int(strength.argmax())-11)<=3
                and strength.max()>=max(4,1.25*np.median(strength)))
    return (rail(im[108:402,106:130]) and rail(im[108:402,466:490])
            and rail(im[93:117,120:476].swapaxes(0,1)))

def guards(image):
    return tuple(image[y:b,x:r].copy()for x,y,r,b in ((666,74,744,91),(689,12,752,32),(286,437,355,463),(401,441,466,461),(464,15,521,37),
        (320,14,385,40),(640,173,700,196),(640,269,700,292),(640,365,700,388),
        (742,139,805,197),(742,235,805,293),(742,331,805,389),(412,19,436,39),(686,121,758,138),
        (598,108,810,146),(598,204,810,242),(598,300,810,338)))
def reading(data,title,reason,*,limits=False):
    """Retain independent evidence while withdrawing every executable action."""
    fields=("match","round","phase","hero","receipts","facts","entryFee","venue","journal",
            "catalogueSupport","previewValue","uiBoard","identified","gridNote","gridRetained")
    keep={k:data[k] for k in fields if k in data}
    if data.get("refining") and data.get("readOnly"):
        keep["refining"]=True
    if not limits and data.get("q") and data.get("phase") in ("buy","lot","bid","pub"):
        keep["previewValue"]=dict(label="上次读数",values=list(data["q"]))
    if limits:
        for k in ("hist","q","closed","spent","packing","identified","rare"):
            if k in data:keep[k]=data[k]
        keep["cards"]=[dict(c,fee=None,gain=None) for c in data.get("cards",[])]
        keep["lotWatch"]=True
    return dict(keep,mode="read",title=title,reason=reason,readOnly=True)

def price_retry(data, view):
    # Only retry an invalidated live price. Retain all stale-view guards.
    return bool(data.get("phase") == "bid" and data.get("cap") and
                data.get("currentPrice") and view.get("cap") and not view.get("currentPrice"))


def guard_view(data,original,latest,age):
    if age>1.8:
        return reading(data,"正在更新估值","暂不出价，已确认线索仍保留")
    if not original or not latest:return data
    def changed(j):
        delta=np.abs(original[j].astype('int16')-latest[j])
        return np.count_nonzero(delta.max(2)>65)>=5
    if data.get('currentPrice') and (age>.55 or (len(latest)>13 and len(original)>13 and changed(13))):
        return {k:v for k,v in data.items() if k not in ('currentPrice','currentCover','rivalJump')}
    if len(latest)>12 and (data.get('slot') or data.get('lotPriority') or data.get('buyOptions')
                           or (data.get('rush') or {}).get('take')):
        from recognition.countdown import zero_digit
        if zero_digit(latest[12].max(2)):
            return reading(data,'倒计时结束','等待加时或切换')
    if data.get('rush') and data['rush'].get('take') and (age>.6 or any(changed(j) for j in (0,1,2,3,4))):
        return status('重新核对抢拍','阶段或费用变化，暂不抢拍')
    if (data.get('cards') or data.get('quickQuote')) and data.get('phase') in ('buy','lot'):
        if any(changed(j) for j in (0,4,5)):
            return reading(data,'核对当前阶段','轮次或投入待确认，暂不操作')
        for j in (9,10,11):
            def received(image):
                b,g,r=np.moveaxis(image[j].astype('int16'),2,0)
                return np.count_nonzero((g>r+40)&(g>92)&(g>b+26))>330
            if received(original)!=received(latest):
                return reading(data,'核对已选线索','选择状态已变化，暂停购买')
        if age>.65:
            # The menu still matches, but never reuse a stale price or action.
            view=reading(data,'正在更新线索收益','上次估算 · 暂不操作')
            caps=[c.get('budget') for c in data.get('cards',[])] or (data.get('quickQuote') or {}).get('caps',[])
            if len(caps)==3 and min(len(original),len(latest))>=17 and not data.get('lotPending') and not any(changed(j) for j in (14,15,16)):
                view['quickQuote']=dict(caps=list(caps),sparse=[],batches=0)
            return view
        if any(changed(j) for j in (6,7,8)):
            if data.get('quickQuote') and data['phase']=='lot':return data
            if data['phase']=='lot':
                return reading(data,'线索竞拍上限','领先时勿切换，被超过后可重选',limits=True)
            return reading(data,'核对线索价格','价格变化，暂不购买')
    return data

def status(title,reason=''):
    return dict(mode='wait',title=title,reason=reason)

class Rounds:
    def __init__(self,reader,folder=None,*,defer=False):
        self.diagnostics=Diagnostics()
        self.defer=defer
        self.reader=reader;self.log=Journal(folder);self.active=False;self.archive=None
        self.detected=None;self.candidate=None;self.last_seen=0;self.last_done=None;self.match=0
        self.lock=threading.RLock();self.zero=False;self.after=False
    def close(self,reason):
        with self.lock:
            if self.archive:self.archive.reset()
            if self.active:
                if self.defer:self.log.defer_finish(reason)
                else:self.log.finish(reason)
                self.active=False
            self.reader.reset();self.zero=False;self.last_done=None;self.candidate=None;self.after=False
    def feed(self,im,role='auto',reach='auto',*,original=None,stamp=None,cropped=False):
        now=time.monotonic()
        if self.defer and not self.active and self.log.pending:
            self.log.collect()
            if self.last_done and self.log.last_stock:
                stock=self.log.last_stock
                label=f"{stock['known']}/{len(stock['items'])} 件 · {stock['reason']}"
                self.last_done=dict(self.last_done,stockSummary=label,reason=self.last_done['reason']+' · '+label)
        self.reader.diagnostic_stage="phase"
        phase=self.reader.stage(im);self.detected=phase
        if self.active and now-self.last_seen>60:self.close('idle')
        if cropped and phase in ('buy','pub','lot','bid') and not grid_aligned(im):
            self.candidate=None
            return status('格盘未对齐','暂停建议 · 请检查黑边或切回 16∶9')
        if not self.active:
            # Never create a journal for the launcher, loading screens or the lobby.
            if phase not in ('buy','pub','lot','bid') or (phase=='bid' and self.after and now-self.last_seen<8):
                self.candidate=None
                if self.last_done and now-self.last_seen<8:return self.last_done
                return status('等待下一局' if self.after else '已连接游戏','选购或终拍出现后自动识别场次')
            if self.candidate!=phase:
                self.candidate=phase
                return status('发现拍卖界面','正在核对场次')
            self.reader.reset()
            # Start the journal even if we joined after selection. Reader.room
            # still requires the room-specific private price or final bid step.
            self.reader.started=True
            self.active=True;self.after=False;self.match+=1;self.zero=False
            self.log.begin(self.reader)
            if self.defer and getattr(self.reader,"stream",None):
                self.log.prepare_opening(self.reader)
        if phase!='idle':self.last_seen=now
        self.reader.options(role,reach)
        context=None
        if self.archive and self.archive.active:
            context=dict(role=role,reach=reach,hero=self.reader.hero,round=self.reader.lastRound,venue=self.reader.venue)
        self.reader.user_zero=self.zero and not self.reader.paid_seen
        try:
            x=self.reader.read(im)
        except Exception as exc:
            self.diagnostics.failed(exc)
            self.reader.lastkey=None
            x=dict(status('正在重新读取','识别异常，已撤回旧建议。'),error=type(exc).__name__)
        self.reader.diagnostic_stage="journal"
        if self.reader.paid_seen:self.zero=False
        x['ms']=round(1000*(time.monotonic()-now))
        if x['mode']=='done':
            receipt=x.get('receipt')
            x['title']='本局结束 · 等待下一局'
            label=receipt or x.get('valueOnly')
            if label:
                x['reason']='货值 '+format(label['value'],',')+(' 币 · 三项已核实' if receipt else ' 币 · 盈亏未核实')
                if label.get('costSource')=='animation':
                    x['reason']=f"货值 {label['value']:,} · 获拍者花费推算 {label['cost']:,}"
                elif label.get('reason')=='below_bid':
                    x['reason']=f"货值 {label['value']:,} · 花费低于终拍价，已剔除"
            elif x.get('settlementEnded'):x['reason']='结算未读稳 · 不用于校准'
            else:x['reason']='新一局自动接续'
        with self.lock:
            if context is not None:
                self.archive.observe(self.log,self.reader,x,phase,im,original,stamp or now,context)
            self.log.frame(self.reader,x,im,phase)
            if x['mode']=='done':
                finished=phase=='settle' or bool(x.get('settlementEnded'))
                self.close('settle' if finished else 'round_reset')
                stock=getattr(self.log,'last_stock',None)
                if stock:
                    x['stockSummary']=str(stock['known'])+'/'+str(len(stock['items']))+' 件 · '+stock['reason']
                    x['reason']+=' · '+x['stockSummary']
                self.after=finished
                self.last_seen=now
                self.last_done=x
            x.update(seq=self.log.seq,journal=self.log.status(),match=self.match)
        return x
    def ack(self,x,action,ms,skips=0,cue=None):
        with self.lock:
            if self.active and x.get('match')==self.match and x.get('seq'):
                age=round(1000*(time.monotonic()-self.log.tick))
                self.log.ui(json.dumps([[x['seq'],action,age,ms,1,skips]]))
                if cue:self.log.write('cue',seq=x['seq'],kind=cue)


def upgrade_ready(root,version,active):
    """Accept only an installed sibling version. Never interrupt an active round."""
    import re
    if active:return False
    try:
        new=(root/'native'/'current.txt').read_text(encoding='ascii').strip()
        return bool(re.fullmatch(r'v[0-9]{1,5}',new) and new!=version and
                    (root/new/'app'/'desktop.py').is_file())
    except (OSError,UnicodeError):return False


def capture_profile(build):
    # Avoid asking older WGC implementations for optional session properties.
    return 'limited' if build>=26100 else 'no_interval' if build>=19041 else 'default'


def capture_options(profile):
    return dict(cursor_capture=None if profile=='default' else False,
                minimum_update_interval=55 if profile=='limited' else None)


def capture_failure(exc):
    # Native messages can include paths. Export only fixed labels and numeric codes.
    import re
    message=str(exc).lower()
    code=getattr(exc,'winerror',None)
    if not isinstance(code,int):code=getattr(exc,'hresult',None)
    match=re.search(r'\b0x([0-9a-f]{8})\b',message)
    if not isinstance(code,int):code=int(match[1],16) if match else None
    if isinstance(exc,ValueError) and message=='需要游戏窗口':kind='target_changed'
    elif code in (5,0x80070005,-2147024891) or 'access is denied' in message:kind='access_denied'
    elif 'graphicscaptureitem' in message:kind='capture_item'
    elif 'interval' in message:kind='interval'
    elif 'cursor' in message:kind='cursor'
    elif 'directx' in message or 'd3d' in message:kind='graphics'
    elif 'not supported' in message:kind='unsupported'
    else:kind='start_failed'
    return dict(reason=kind,code=code,exception=type(exc).__name__)


class CaptureSession:
    """GUI-owned connection. Each attempt has its own frame buffer and lifetime."""
    def __init__(self, factory, build=26100):
        self.profile=capture_profile(build)
        self.attempts=0
        self.failures=[]
        self.factory=factory
        self.event=threading.Event()
        self.current=None
        self.starting=None
        self.jobs=[]
        self.error=None

    @property
    def ctrl(self):
        return self.current and self.current.ctrl

    @property
    def packet(self):
        stream=self.current
        return stream.packet if stream else None

    @property
    def geometry(self):
        stream=self.current
        return stream.geometry if stream else None

    def stop(self):
        if self.starting:
            self.starting[1].set()
            self.starting=None
        if self.current:
            self.current=None
            self._release.set()
        self.error=None

    def failed(self, failure):
        self.failures.append(dict(failure,attempt=self.attempts,profile=self.profile))
        if len(self.failures)>5:del self.failures[2]  # Keep initial and latest attempts.
        reason=failure['reason']
        self.error='捕获失败 · 设置里导出诊断'
        if self.profile=='print_window':
            self.profile='default'
        elif reason=='capture_item' and self.profile=='default':
            self.profile='print_window'
            self.error='正在尝试窗口兼容捕获'
            return
        if reason=='access_denied':
            self.error='访问被拒 · 请检查窗口捕获权限'
        elif reason=='target_changed':
            self.error='游戏窗口已变化，正在重连'
        elif reason=='frame_error':
            self.error='请核对窗口尺寸或导出诊断'
        elif self.profile!='default':
            self.profile='no_interval' if self.profile=='limited' and reason!='cursor' else 'default'
            self.error='正在尝试兼容捕获'

    def poll(self, hwnd, now):
        self.jobs=[t for t in self.jobs if t.is_alive()]
        if self.starting:
            stream,release,ready,at=self.starting
            if ready.is_set():
                self.starting=None
                if stream.ctrl:
                    self.current=stream
                    self._release=release
                    self.error=None
                    return True
                self.failed(stream.failure or dict(reason='no_control'))
            elif now-at>=6:
                self.stop()
                self.failed(dict(reason='timeout'))
            else:
                return None
            return False
        if self.current:
            self.error=self.current.error
            return None
        # Bound even permanently stuck driver calls. Retired attempts
        # cannot publish a packet or overwrite a newer session's state.
        if len(self.jobs)>=2:
            self.error='等待系统释放画面连接'
            return None
        stream=self.factory()
        self.attempts+=1
        stream.profile=self.profile
        stream.failure=None
        stream.event=self.event
        release=threading.Event()
        ready=threading.Event()
        self.starting=stream,release,ready,now
        def run():
            try:
                stream.attach(hwnd)
            except Exception as exc:
                stream.failure=capture_failure(exc)
                try:stream.stop()
                finally:ready.set()
                return
            ready.set()
            if not stream.ctrl:return
            try:
                if stream.profile=='print_window':
                    stream.pump(release)
                else:
                    release.wait()
            finally:
                stream.stop()
        thread=threading.Thread(target=run,daemon=True,name='window-connect')
        self.jobs.append(thread)
        thread.start()
        return None

class ReaderCommands:
    """Only the analyzer applies menu actions, before processing the next packet."""
    def __init__(self):
        from queue import SimpleQueue
        self.queue=SimpleQueue()

    def send(self, match, action, value=None):
        self.queue.put((match,action,value))

    def apply(self, rounds):
        from queue import Empty
        while True:
            try:
                match,action,value=self.queue.get_nowait()
            except Empty:
                return
            if not rounds.active or match!=rounds.match:
                continue
            if isinstance(action,tuple) and action[0]=='freeRoom':
                rounds.reader.select_free_room(action[1])
            elif action=='zero' and not rounds.reader.paid_seen:
                rounds.zero=not rounds.zero
            elif action=='refresh' and not rounds.reader.done and rounds.reader.phase!='settle':
                rounds.reader.refresh_grid()
            elif action=='opponent':
                rounds.reader.remielle=value
