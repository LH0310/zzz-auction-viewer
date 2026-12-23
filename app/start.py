"""One-seat, localhost-only viewer. Nothing here sends mouse or keyboard events."""
import os,sys,threading,time,json,subprocess,webbrowser,secrets,urllib.request
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from viewer_version import DISPLAY_VERSION as VERSION
BASE=Path(__file__).resolve().parent
def html_template():
    from profile_mode import LOCAL
    html=(BASE/'index.html').read_text(encoding='utf8').replace('__VIEWER_VERSION__',VERSION)

    if LOCAL:
        html=html.replace('大众场使用同场统计，新贵场使用 50 局，富豪场使用 392 局。','使用训练权重与场次统计。头像和品类使用训练模型，货值分布由场次统计校准。').replace('<body>','<body><p>统计模型 · 本地识别 · 仅供研究</p>')
    return html
os.chdir(BASE)
if not sys.stdout:sys.stdout=open(os.devnull,'w')
if not sys.stderr:sys.stderr=open(os.devnull,'w')
import journal,grid_archive,sqlite3,zlib
log=journal.Journal()
PORT=18779
HOST='127.0.0.1:'+str(PORT)
URL='http://'+HOST
token=secrets.token_hex(20)
lock=threading.Lock()
reader=None
run_id=None
last=time.monotonic()
ready='loading'
def init():
    global reader,ready,cv,np
    try:
        from reader import Reader,cv,np
        reader=Reader()
        ready='ready'
    except Exception as exc:
        ready='error'
        (BASE/'startup-error.txt').write_text(type(exc).__name__+' '+str(exc)[:255],encoding='utf8')
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*x):pass
    def send(self,data,typ='application/json',status=200):
        out=data if isinstance(data,bytes)else json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',typ+'; charset=utf-8')
        self.send_header('Content-Length',str(len(out)))
        self.send_header('Cache-Control','no-store')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Permissions-Policy','camera=(), microphone=(), geolocation=(), display-capture=(self)')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'")
        self.end_headers()
        try:self.wfile.write(out)
        except (ConnectionError,TimeoutError):pass
    def do_GET(self):
        global last
        if self.headers.get('Host')!=HOST:return self.send({},status=403)
        if self.path=='/':
            last=time.monotonic()
            return self.send(html_template().replace('__NONCE__',token).encode('utf8'),'text/html')
        if self.path=='/ready':return self.send({'app':'auction-display-16','status':ready})
        return self.send({},status=404)
    def do_POST(self):
        global last,run_id
        if self.headers.get('Host')!=HOST or self.headers.get('Origin')!=URL or self.headers.get('X-Viewer-Key')!=token:return self.send({},status=403)
        if reader is None:return self.send({'error':'loading'},status=503)
        try:n=int(self.headers.get('Content-Length','0'))
        except ValueError:n=-1
        if n<0 or n>600000:return self.send({},status=413)
        self.connection.settimeout(3)
        data=self.rfile.read(n);last=time.monotonic()
        if self.path=='/ping':return self.send({'ok':True})
        if self.path=='/benchmark':
            import benchmark
            result,status=benchmark.run(log)
            return self.send(result,status=status)
        if self.path=='/grid':
            try:
                game,sep,raw=data.decode('ascii').partition('/')
                if not journal.NAME.fullmatch(game) or not raw.isdigit() or len(raw)>10:
                    return self.send({},status=400)
                source=journal.locate(log.folder, game)
                if not source.is_file() or source.is_symlink():return self.send({},status=404)
                import base64,cv2
                crop=grid_archive.image(log.folder,game,int(raw))
                return self.send({'seq':int(raw),'image':'data:image/png;base64,'+base64.b64encode(
                    cv2.imencode('.png',crop)[1]).decode('ascii')})
            except (OSError,sqlite3.Error,ValueError,LookupError,zlib.error):
                return self.send({},status=404)
        if self.path=='/stock':
            from item_prior import archive
            from stock import ROOMS
            ledger=archive(log.folder)
            return self.send({'rooms':[ledger.before('9999',r).show() for r in ROOMS.values()]})
        if self.path in ('/history','/review','/diagnostic'):
            try:
                files=journal.paths(log.folder)
                if self.path=='/history':
                    return self.send({'games':[p.stem for p in files]})
                game=data.decode('ascii')
                if not journal.NAME.fullmatch(game):return self.send({},status=400)
                path=next((p for p in files if p.stem==game),None)
                if not path:return self.send({},status=404)
                if self.path=='/diagnostic':
                    from match_diagnostic import export_match
                    if not path.is_file() or path.is_symlink():return self.send({},status=404)
                    try:
                        return self.send(export_match(path, bool(log.file and log.id==game)))
                    except (ValueError,RecursionError):
                        return self.send({},status=422)
                value=journal.replay(path,include_board=True)
                if log.file and log.id==game:
                    value['end']='active'
                    value['gridStats']=log.status().get('grid')
                try:value['gridFrames']=grid_archive.timeline(log.folder,game)
                except (OSError,sqlite3.Error,ValueError):
                    value['gridFrames']=[];value['gridReadFailed']=True
                stock=value.get('stock')
                if stock:
                    from stock import NAMES,ITEMS
                    for t in stock['items']:
                        if 'id' in t:
                            j=t['id'];t['name']=NAMES[j];t['price']=ITEMS[j][4];t['c']=ITEMS[j][1]
                        if 'options' in t:t['choices']=[NAMES[i] for i in t['options']]
                    if stock.get('saved'):
                        try:
                            import base64,cv2
                            from stock import screenshot
                            pic=screenshot(path)
                            if pic is not None:stock['image']='data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',pic)[1]).decode()
                        except (OSError,ValueError,KeyError,IndexError,cv2.error):pass
                return self.send(value)
            except (OSError,ValueError,TypeError,KeyError):
                return self.send({},status=400)
        with lock:
            if self.path=='/start':
                reader.reset();run_id=secrets.token_hex(12)
                return self.send({'run':run_id,'journal':log.begin(reader)})
            if not run_id or run_id!=self.headers.get('X-Run'):return self.send({},status=409)
            log.ui(self.headers.get('X-Viewer-Events'))
            if self.path=='/stop':
                saved=log.finish(self.headers.get('X-End','manual'))
                run_id=None;reader.reset();return self.send({'ok':True,'journal':saved})
            if self.path!='/frame' or not data:return self.send({},status=400)
            tic=time.perf_counter()
            try:
                im=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR)
                if im is None or im.shape!=(480,852,3):return self.send({},status=400)
                reader.options(self.headers.get('X-Role'),self.headers.get('X-Reach'))
                reader.user_zero=self.headers.get('X-Zero')=='1' and not reader.paid_seen
                out=reader.read(im)
            except Exception as e:
                reader.lastkey=None
                out={'mode':'wait','title':'暂停建议','reason':'识别失败，等待下一次清晰画面。','error':type(e).__name__}
            out['ms']=round(1000*(time.perf_counter()-tic))
            log.frame(reader,out,im)
            if out.get('mode')=='done':
                log.finish('settle' if reader.phase=='settle' or out.get('settlementEnded') else 'round_reset')
                run_id=None;reader.reset()
            out.update(seq=log.seq,journal=log.status())
            return self.send(out)
def open_panel(logs=False):
    address=URL+('/#logbook' if logs else '/')
    for root in ('ProgramFiles(x86)','ProgramFiles','LOCALAPPDATA'):
        exe=Path(os.environ.get(root,''))/'Microsoft/Edge/Application/msedge.exe'
        if exe.is_file():
            subprocess.Popen([str(exe),'--app='+address,'--window-size=620,900'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            return
    webbrowser.open(address)
def main():
    global last
    launch='--headless'not in sys.argv
    try:server=ThreadingHTTPServer(('127.0.0.1',PORT),Handler)
    except OSError:
        with urllib.request.urlopen(URL+'/ready',timeout=2)as r:assert json.load(r)['app']=='auction-display-16'
        if launch:open_panel()
        return
    server.timeout=1
    threading.Thread(target=init,daemon=True).start()
    if launch:open_panel()
    try:
        while time.monotonic()-last<100:server.handle_request()
    finally:
        with lock:log.finish('idle' if time.monotonic()-last>=100 else 'shutdown')
        server.server_close()
if __name__=='__main__':main()
