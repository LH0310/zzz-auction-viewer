"""Window-only observer. No desktop capture, keyboard hooks or input automation."""
import ctypes,os,sys,time,threading,json,traceback
from pathlib import Path
import bid_welcome
from profile_mode import PROFILE as HOME, LOCAL
from viewer_version import VERSION, DISPLAY_VERSION, identity
# The policy tables are small. Do not fan out BLAS worker teams in the
# game process's vicinity. This variable only affects this helper process.
os.environ['OPENBLAS_NUM_THREADS']='1'
APP=Path(__file__).resolve().parent
NATIVE=HOME/"native"
NATIVE.mkdir(parents=True,exist_ok=True)
if not sys.stdout:sys.stdout=open(os.devnull,'w')
if not sys.stderr:sys.stderr=open(os.devnull,'w')
def save(file,values):
    try:
        path=NATIVE/file;tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(values,ensure_ascii=False),encoding='utf8')
        tmp.replace(path)
        return True
    except OSError:return False
def failure(exc):
    save('desktop-error.json',dict(version=DISPLAY_VERSION,**identity(),type=type(exc).__name__,
         trace=[(Path(f.filename).name,f.lineno,f.name)for f in traceback.extract_tb(exc.__traceback__)[-8:]]))
if __name__ != '__mp_main__':
    try:
        from window_scale import initialize
        initialize()
        import tkinter as tk
        from reader import Reader
        from contour_v2 import decoder
        from desktop_core import still_in_view,ReaderCommands,CaptureSession,Rounds,position,status,guard_view,price_retry,upgrade_ready
        from native_capture import WindowFeed,boxes,foreground,find_game,game,u,pid
        from strip import Strip
        from alerts import Tracker,Player,NOTES,LABELS
    except BaseException as exc:
        failure(exc)
        raise

def preferences():
    from adaptive import preferences as base_preferences
    defaults=dict(base_preferences(NATIVE/'preferences.json'),role='auto',reach='auto',reachVersion=2)
    try:
        src=json.loads((NATIVE/'preferences.json').read_text(encoding='utf8'))
        for k,allowed in dict(role=['auto','miyabi','general'],reach=['auto','50','80','95']).items():
            if k=='reach' and src.get('reachVersion')!=2:continue
            if type(src.get(k))==type(defaults[k]) and src[k] in allowed:defaults[k]=src[k]
    except (OSError,ValueError,KeyError,TypeError):pass
    return defaults

class Analyzer:
    """Single owner of Reader. Drop superseded frames instead of accumulating a queue."""
    def __init__(self,feed,prefs,folder=None):
        # OCR and capture repeatedly re-enter Python while a background
        # layout search is running. Keep the interpreter handoff short.
        sys.setswitchinterval(min(.001,sys.getswitchinterval()))
        self.feed=feed;self.result=None;self.prefs=prefs;self.epoch=0
        self.running=True;self.enabled=False;self.reset_at=0;self.reason='shutdown'
        self.rounds=Rounds(Reader(),folder,defer=True)
        from recognition.failure_frames import Recorder, enabled
        self.rounds.archive=Recorder(self.rounds.log.folder,enabled(NATIVE))
        self.rounds.log.monitor = os.getenv("AUCTION_PERF_LOG", "0") != "0"
        from box_stream import desktop_stream
        self.stream=self.rounds.reader.stream=desktop_stream(NATIVE)
        if os.getenv("AUCTION_PEER","0")!="0" and folder is None:
            self.stream.attach(NATIVE/"sampler-peer.json")
        self.rounds.log.warm_opening()
        self.price_wake=threading.Event()
        self.commands=ReaderCommands()
        self.options=(prefs["role"],prefs["reach"])
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
    def change(self,enabled,reason=None):
        self.enabled=False;self.epoch+=1
        self.result=None
        if reason:
            self.reason=reason;self.reset_at=self.epoch
        self.options=(self.prefs["role"],self.prefs["reach"])
        self.after=time.monotonic()
        self.enabled=enabled;self.feed.event.set()
    def settlement(self,stamp,small,client):
        # Only the verified game client can reach this callback. The raw
        # buffer expires on return; the journal owns its snapshot.
        if not self.enabled or not (self.rounds.active or self.rounds.candidate):
            return
        archive=self.rounds.log.settlement_image
        if self.rounds.active and archive is not None and self.rounds.reader.stage(small)=="settle":
            archive.observe(stamp,small,client)
        if self.rounds.archive.can_capture:
            from recognition.failure_frames import native_copy
            return native_copy(client)

    def loop(self):
        prev=0;handled=0
        try:
            decoder.enable_cuda()
            from recognition.screen import warm_ocr
            warm_ocr(self.rounds.reader.engine)
            while self.running:
                self.feed.event.wait(.35);self.feed.event.clear()
                epoch=self.epoch
                if self.reset_at!=handled:
                    handled=self.reset_at;self.rounds.close(self.reason)
                self.commands.apply(self.rounds)
                p=self.feed.packet
                if not self.enabled or not p or p[0]<=self.after or p[0]<=prev:continue
                stamp,im,key=p[:3];prev=stamp
                if time.monotonic()-stamp>.65:continue
                self.rounds.diagnostics.begin()
                try:
                    stream=self.feed.current
                    if stream is not None and stream.settlement_observer is None:
                        stream.settlement_observer=lambda ts,small,client,owner=stream: (
                            self.settlement(ts,small,client) if self.feed.current is owner else None)
                    self.rounds.reader.bid_preference=self.prefs.get("bidPreference","return")
                    x=self.rounds.feed(im,*self.options,original=p[3] if len(p)>3 else None,stamp=stamp)
                    reader=self.rounds.reader
                    recognition=0.
                    if self.rounds.active and reader.phase in ("buy","lot") and "ms" in x:
                        recognition=getattr(reader,"recognition_cpu",0.)
                    self.stream.latency(time.monotonic()-stamp,recognition)
                except Exception as exc:
                    self.rounds.diagnostics.failed(exc)
                    failure(exc);x=status('重新核对画面','本帧无法识别，已撤回建议')
                try:
                    self.rounds.diagnostics.finish(self.rounds,x)
                except Exception as exc:
                    self.rounds.diagnostics.failed(exc)
                if self.epoch==epoch and self.enabled:
                    self.result=(epoch,x,key,stamp)
                # Background lobby detection is deliberately cheap.
                if not self.rounds.active:time.sleep(.18)
                elif x.get('phase')=='bid' and 'cap' in x:
                    # A changed digit can invalidate a quote while we sleep.
                    # Wake only for a newer capture, never replay old pixels.
                    self.price_wake.wait(.08)
                    self.price_wake.clear()
                elif x.get('phase')!='lot':time.sleep(.04)
        finally:
            decoder.close()
            self.rounds.close('shutdown')
            self.rounds.archive.close()
            self.stream.close()
    def close(self):
        self.running=False;self.feed.event.set()
        self.thread.join(6)
        # The serial writer owns file handles until its queue drains.
        # Interpreter shutdown also waits for outstanding executor tasks.

class Viewer:
    def __init__(self,root):
        self.root=root;self.prefs=preferences();self.strip=Strip(root,self.action)
        self.welcome=bid_welcome.needs_choice(NATIVE/"preferences.json")
        self.cues=Tracker();self.audio=Player();self.demo=0
        self.root.report_callback_exception=self.on_error
        self.feed=CaptureSession(WindowFeed,sys.getwindowsversion().build);self.worker=Analyzer(self.feed,self.prefs)
        self.rounds=self.worker.rounds
        self.target=None;self.last_hw=0;self.next_find=0;self.last_check=0;self.next_start=0
        self.fore=False;self.force_until=0;self.last_shape=None;self.started=0
        self.note='';self.pending=False;self.last_action=None;self.panel=None
        self.review=None;self.latest=status('启动中');self.last_status=None;self.stopping=False;self.code=0
        self.root.protocol('WM_DELETE_WINDOW',self.finish)
    def on_error(self,typ,exc,tb):
        failure(exc);self.finish(1)
    def finish(self,code=0):
        if self.stopping:return
        self.stopping=True;self.code=code
        self.audio.put(None)
        self.strip.hide();self.feed.stop();self.worker.close()
        if self.panel:self.panel.close()
        self.report('updating' if code==77 else 'closed')
        self.root.destroy()
    def report(self,state):
        value=dict(version=DISPLAY_VERSION,**identity(),state=state,pid=os.getpid(),target=bool(self.target),
                   capture=bool(self.feed.ctrl),active=self.rounds.active,match=self.rounds.match,
                   gridError=((self.latest.get('journal') or {}).get('grid') or {}).get('error'),
                   sound=self.prefs['sound'],soundError=self.audio.error,vision=decoder.status(),sampling=self.worker.stream.hardware(),
                   market=(self.latest.get('marketInfo') or None),
                   update=self.pending,screen=[u.GetSystemMetrics(0),u.GetSystemMetrics(1)],
                   geometry=self.feed.geometry,stage=self.rounds.detected if self.feed.packet else None,
                   mode=self.latest.get('mode'),reader_alive=self.worker.thread.is_alive())
        opening = self.rounds.log._opening
        value["historyReady"] = bool(opening and opening.done() and not opening.exception())
        if value["historyReady"]:
            value["repeatBoxes"] = len(opening.result()[1].repeat_index.boxes)
        value["failureFrames"]=self.rounds.archive.status()
        peer=self.worker.stream.peer
        if peer:
            self.worker.stream.game_active=self.rounds.active
            value['peer']=peer.status()
        value['saving']=sum(not f.done() for f in self.rounds.log.pending.copy())
        if self.last_status!=value and save('status.json',value):
            self.last_status=value
    def choose(self,k,v):
        if k=="bidPreference":
            self.welcome=False
        self.prefs[k]=v;save('preferences.json',self.prefs)
        if k in ('sampling','maximum'):self.worker.stream.set_policy(self.prefs)
        if k in ('role','reach'):self.worker.change(self.worker.enabled)
    def export_connection(self):
        # Build a separate report. status.json and the journal contain unrelated data.
        box=boxes(self.target) if self.target else None
        geometry=self.feed.geometry or {}
        report=dict(schema=2,recognition=self.rounds.diagnostics.report(self.worker,self.feed.packet),
                    version=DISPLAY_VERSION,**identity(),windowsBuild=sys.getwindowsversion().build,
                    target=bool(self.target),foreground=self.fore,paused=self.prefs['paused'],
                    capture=bool(self.feed.ctrl),frameReceived=self.feed.packet is not None,
                    client=box[2][2:] if box else None,frame=geometry.get('frame'),
                    frameError=bool(self.feed.current and self.feed.current.error),
                    profile=self.feed.profile,attempts=self.feed.attempts,failures=self.feed.failures)
        report['sampling']=self.worker.stream.hardware()
        log=self.rounds.log
        monitor=log.hardware
        if monitor:
            from contour_v2 import decoder
            from hardware import vision
            report['gridBackend']=vision(decoder,log.cuda_base)
            latest=monitor.latest
            if latest:
                t,metrics=latest
                report['hardware']=dict(metrics,ageMs=max(0,round((time.monotonic()-monitor.tick)*1000)-t))
        if not save('connection.txt',report):
            from tkinter import messagebox
            messagebox.showerror('导出诊断失败','无法写入本地诊断文件，请检查磁盘空间和写入权限。')
            return
        try:os.startfile(str(NATIVE/'connection.txt'))
        except OSError:
            from tkinter import messagebox
            messagebox.showinfo('已导出诊断','请用记事本打开 '+str(NATIVE/'connection.txt'))

    def action(self,key):
        if bid_welcome.select(self,key):return
        if isinstance(key,tuple) and key[0]=='freeRoom':
            if key[1] in self.latest.get('freeRooms',()) and self.worker.enabled:
                self.worker.commands.send(self.latest.get('match'),key)
                self.worker.change(True)
            return
        if key=='diagnose':
            self.export_connection()
            return
        if key=='sound':
            self.choose('sound',not self.prefs['sound'])
            if not self.prefs['sound']:self.audio.cancel()
            return
        if key=='preview':
            self.audio.put(tuple(NOTES)[self.demo%len(NOTES)])
            self.demo+=1
            return
        if isinstance(key,tuple) and key[0]=='choose':
            _,k,v=key
            if k=='opponent':self.set_opponent(v)
            elif k=='bidPreference' or self.prefs[k]!=v:self.choose(k,v)
            return
        if key in ('manual_options','sampling_options'):
            self.manual_options=key=='manual_options'
            return
        if self.strip.menu and key in ('prefs','expand','clear'):
            self.strip.menu=None
            self.strip.expanded=self.strip.before if key!='expand' else False
            if key=='clear':self.detach('manual')
            return
        if key=='exit':self.finish();return
        if key=='pause':
            self.choose('paused',not self.prefs['paused'])
            self.detach('manual');self.next_find=0;self.next_start=0
        if key=='expand':
            self.strip.expanded=not self.strip.expanded
        if key=='refresh' and self.latest.get('match') and self.worker.enabled:
            self.worker.commands.send(self.latest['match'],'refresh')
            self.worker.change(True)
            self.worker.price_wake.set()
            self.strip.stop_motion()
            self.review=self.ack=None
            self.audio.cancel()
            self.latest=status('正在重读格盘','保留本局线索和投入')
            self.strip.draw(self.latest,False,self.pending)
            return
        if key=='zero' and (self.latest.get('allowZero') or self.latest.get('feeSource')=='confirmed_zero'):
            self.worker.commands.send(self.latest.get('match'),'zero')
            self.worker.change(self.worker.enabled)
        if key in ('details','logs'):
            from details import Panel
            if not self.panel:self.panel=Panel(self.rounds,self.detail_snapshot)
            self.panel.show(logs=key=='logs')
        if key=='prefs':
            self.manual_options=False
            self.strip.before=self.strip.expanded
            self.strip.expanded=True
            self.strip.menu=(self.prefs.copy(),self.rounds.active,self.rounds.reader.remielle)
    def detail_snapshot(self):
        if not self.fore and self.rounds.active and self.review and self.review.get('match')==self.rounds.match:
            view={k:v for k,v in self.review.items() if k not in ('slot','bid','highest','risk','cap','remaining','allowZero','economics','bidPlan')}
            view.update(mode='read',title='切出游戏前的快照',reason='仅供回看 · 切回游戏后重新核价',archived=True)
            return view
        return self.latest
    def set_opponent(self,v):
        if self.rounds.active:
            self.worker.commands.send(self.rounds.match,'opponent',v)
            self.worker.change(self.worker.enabled)
    def detach(self,reason):
        self.worker.change(False,reason);self.feed.stop()
        self.latest=status('重新连接中');self.target=None;self.fore=False
        self.note='';self.last_shape=None;self.strip.fixed=None
    def connect(self,now):
        if self.prefs['paused']:return
        if now>=self.next_find:
            self.next_find=now+.8
            hw=find_game()
            if self.target and (hw!=self.target or not game(self.target) or self.last_hw!=pid(self.target)):
                self.detach('disconnected')
            if hw and not self.target:
                self.target=hw;self.last_hw=pid(hw);self.next_start=0
        if not self.target:return
        front=foreground()
        # The same verified game HWND remains the sole capture source.
        # Visiting the local detail page must not tear down the stream.
        reviewing=bool(self.panel and self.panel.focused())
        fore=still_in_view(front,self.target,self.strip.hwnd,reviewing,u.IsIconic(self.target),
                           self.fore,self.strip.last_press,now)
        if not fore:
            if self.fore:
                self.worker.change(False);self.feed.stop();self.fore=False
            if self.rounds.active and now-self.rounds.last_seen>60:self.worker.change(False,'idle')
            return
        self.fore=True
        if self.feed.ctrl:
            self.feed.poll(self.target,now)
            age=now-(self.feed.packet[0] if self.feed.packet else self.started)
            if age>6 and not (self.feed.error or '').startswith('请将'):
                self.feed.failed(self.feed.current.failure or dict(reason='frame_error' if self.feed.error else 'no_frame'))
                self.worker.change(False);self.feed.stop();self.next_start=now+1
                self.note='未收到新画面，正在重连'
        if not self.feed.ctrl and now>=self.next_start:
            connected=self.feed.poll(self.target,now)
            if connected:
                self.started=now;self.note=''
                self.worker.change(True)
            elif connected is False:
                self.next_start=now+1
                self.note=self.feed.error
    def snapshot(self,now):
        if self.prefs['paused']:return status('已暂停','已停止读取 · 点继续自动连接')
        if not self.target:return status('等待《绝区零》','打开游戏，进入拍卖后自动识别')
        if not self.fore:return status('等待切回游戏','游戏在后台，已停止读取')
        if self.note or self.feed.error:return status('正在连接窗口',self.note or self.feed.error)
        result=self.worker.result;packet=self.feed.packet
        if not self.worker.thread.is_alive():return status('识别线程已停止','请退出助手再打开')
        if not result or not packet or result[0]!=self.worker.epoch:
            return status('已连接游戏','等候拍卖画面 · 支持 16∶9 和 16∶10')
        _,x,original,stamp=result
        age=now-stamp
        view=guard_view(x,original,packet[2],age)
        action=('shown' if view is x else 'hold' if view.get('cap') else 'stale' if age>1.8 else 'budget')
        if packet[0] > stamp and price_retry(x, view):
            self.worker.price_wake.set()
            self.retry_price = True
        key=stamp,action
        if key!=self.last_action:self.ack=(key,x,action,stamp)
        return view
    def refresh(self):
        if self.stopping:return
        now=time.monotonic()
        if now-self.last_check>=1:
            self.last_check=now
            flag=NATIVE/'show.flag'
            if flag.exists():
                try:flag.unlink()
                except OSError:pass
                self.force_until=now+12;self.strip.fixed=None;self.strip.hide()
            self.pending=upgrade_ready(HOME,VERSION,False)
            if self.pending and not self.rounds.active and all(f.done() for f in self.rounds.log.pending.copy()):
                self.finish(77);return
        self.connect(now)
        self.ack=None
        self.retry_price=False
        self.latest=self.snapshot(time.monotonic())
        self.rounds.archive.check_storage(now)
        warning=self.rounds.archive.warning()
        if warning:self.latest=dict(self.latest,archiveWarning=warning[0])
        if self.fore and self.latest.get('q'):self.review=self.latest
        if not self.rounds.active or self.prefs['paused']:self.review=None
        self.report('paused' if self.prefs['paused'] else 'waiting' if not self.target else
                    'background' if not self.fore else 'connected' if self.feed.packet else 'connecting')
        box=boxes(self.target) if self.target and self.fore else None
        viewing=bool(self.panel and self.panel.focused() and not self.prefs['paused'])
        welcome=bid_welcome.visible(self)
        expanded=welcome or self.strip.expanded
        if self.target and not box and now>self.force_until and not viewing and not welcome:self.strip.hide()
        else:
            if box:
                client,work,_=box
                shape=(client,work)
                if self.last_shape!=shape:self.strip.fixed=None;self.last_shape=shape
                loc=position(client,work,expanded)
            else:
                w=u.GetSystemMetrics(0);h=u.GetSystemMetrics(1);work=(0,0,w,h)
                s=max(.8,min(1.5,h/1080,(w-30)/632))
                W=round(632*s);H=round((304 if expanded else 132)*s)
                loc=(w-W-14,16,W,H,s)
            compact=(not expanded and not self.rounds.active and not self.note and not self.feed.error
                     and not self.latest.get('phase') and self.latest.get('mode')!='done'
                     and self.latest.get('title') in ('已暂停','等待《绝区零》','等待切回游戏','已连接游戏','等待下一局','发现拍卖界面'))
            if compact:
                x,y,w,h,s=loc
                W,H=round(420*s),round(38*s)
                loc=(x+(w-W)//2 if box else x+w-W,y,W,H,s)
            if self.strip.menu:
                preview=LABELS[tuple(NOTES)[self.demo%len(NOTES)]]
                self.strip.menu=(dict(self.prefs,preview=preview,hardware=self.worker.stream.hardware()),
                                 self.rounds.active,self.rounds.reader.remielle,decoder.status(),self.manual_options)
            self.strip.place(loc,work,bool(box) or viewing or now<self.force_until,100 if welcome else self.prefs['alpha'])
            if welcome:bid_welcome.present(self.strip)
            elif compact:
                label=('助手 · 已暂停' if self.prefs['paused'] else '等待《绝区零》' if not self.target else
                       '切回游戏后继续' if not self.fore else '正在核对拍卖阶段' if self.rounds.candidate else
                       '已连接 · 等待下局' if self.rounds.after else '已连接 · 未见拍卖面板')
                if warning and not self.prefs['paused']:label=warning[1]
                self.strip.compact(("模型 · " if LOCAL else "")+label,self.prefs['paused'])
            else:self.strip.draw(self.latest,self.prefs['paused'],self.pending)
            if self.ack:
                self.last_action,data,action,stamp=self.ack
                enabled=(action=='shown' and self.prefs['sound'] and self.rounds.active and
                         data.get('match')==self.rounds.match and self.fore and bool(box) and
                         not self.strip.menu and not self.prefs['paused'] and not compact)
                cue=self.cues.observe(data,time.monotonic(),enabled)
                if cue:self.audio.put(cue)
                self.rounds.ack(data,action,max(0,round(1000*(time.monotonic()-stamp))),cue=cue)
        self.root.after((20 if self.retry_price else 55) if self.fore else 350,self.refresh)

def main():
    cutoff=time.time_ns()
    root=tk.Tk()
    viewer=Viewer(root)
    viewer.refresh()
    from profile_upgrade import pack_history
    stop = threading.Event()
    worker = threading.Thread(target=pack_history, name="history-upgrade",
                              args=(HOME / "logs", stop, lambda: viewer.rounds.active, cutoff))
    worker.start()
    try:
        root.mainloop()
    finally:
        stop.set()
        worker.join()
    return viewer.code

if __name__=='__main__':
    try:code=main()
    except Exception as exc:failure(exc);raise
    sys.exit(code)

