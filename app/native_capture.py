"""Window capture bound exclusively to the selected HWND."""
import ctypes as c
from ctypes import wintypes as w
from pathlib import Path
import sys,time,threading
from desktop_core import belongs,guards,capture_region,capture_profile,capture_options,capture_failure
from window_scale import physical_coordinates
import cv2 as cv
import numpy as np


from windows_capture import WindowsCapture
u=c.windll.user32;k=c.windll.kernel32
cb=c.WINFUNCTYPE(w.BOOL,w.HWND,w.LPARAM)
class Monitor(c.Structure):
    _fields_=[('cbSize',w.DWORD),('rect',w.RECT),('work',w.RECT),('dwFlags',w.DWORD)]

def bind(dll,name,res,*types):
    fn=getattr(dll,name);fn.argtypes=list(types);fn.restype=res;return fn
ancestor=bind(u,'GetAncestor',w.HWND,w.HWND,w.UINT)
monitor=bind(u,'MonitorFromWindow',w.HANDLE,w.HWND,w.DWORD)
getmon=bind(u,'GetMonitorInfoW',w.BOOL,w.HANDLE,c.POINTER(Monitor))
foreground=bind(u,'GetForegroundWindow',w.HWND)
owner=bind(u,'GetWindowThreadProcessId',w.DWORD,w.HWND,c.POINTER(w.DWORD))
openproc=bind(k,'OpenProcess',w.HANDLE,w.DWORD,w.BOOL,w.DWORD)
exe_path=bind(k,'QueryFullProcessImageNameW',w.BOOL,w.HANDLE,w.DWORD,w.LPWSTR,c.POINTER(w.DWORD))
closehandle=bind(k,'CloseHandle',w.BOOL,w.HANDLE)
setpos=bind(u,'SetWindowPos',w.BOOL,w.HWND,w.HWND,c.c_int,c.c_int,c.c_int,c.c_int,w.UINT)
dwm=bind(c.windll.dwmapi,'DwmGetWindowAttribute',c.c_long,w.HWND,w.DWORD,c.c_void_p,w.DWORD)
def pid(hwnd):
    val=w.DWORD();owner(hwnd,c.byref(val));return val.value
def executable(hwnd):
    # PROCESS_QUERY_LIMITED_INFORMATION only, to verify the target filename.
    h=openproc(0x1000,False,pid(hwnd))
    if not h:return None
    try:
        path=c.create_unicode_buffer(1024);size=w.DWORD(1024)
        return Path(path.value).name if exe_path(h,0,path,c.byref(size)) else None
    finally:closehandle(h)
def game(hwnd):
    if not hwnd or not u.IsWindowVisible(hwnd):return False
    cls=c.create_unicode_buffer(128);u.GetClassNameW(hwnd,cls,128)
    if cls.value!='UnityWndClass':return False
    title=c.create_unicode_buffer(256);u.GetWindowTextW(hwnd,title,256)
    if not belongs(title.value,cls.value,None):return False
    return belongs(title.value,cls.value,executable(hwnd))
def find_game():
    found=[]
    @cb
    def visit(hwnd,unused):
        if game(hwnd):found.append(hwnd)
        return True
    u.EnumWindows(visit,0)
    if len(found)==1:return found[0]
    front=foreground()
    return front if front in found else None
def boxes(hwnd):
    if not physical_coordinates():return
    pt=w.POINT(0,0);rect=w.RECT()
    if not u.GetClientRect(hwnd,c.byref(rect)) or not u.ClientToScreen(hwnd,c.byref(pt)):return
    bounds=w.RECT()
    if dwm(hwnd,9,c.byref(bounds),c.sizeof(bounds))!=0:u.GetWindowRect(hwnd,c.byref(bounds))
    display=Monitor();display.cbSize=c.sizeof(display)
    if not getmon(monitor(hwnd,2),c.byref(display)):return
    # A borderless window can cover the taskbar. Its footer is still available.
    mon=display.rect
    z=mon if (pt.x<=mon.left and pt.y<=mon.top and pt.x+rect.right>=mon.right and
              pt.y+rect.bottom>=mon.bottom) else display.work
    return ((pt.x,pt.y,pt.x+rect.right,pt.y+rect.bottom),(z.left,z.top,z.right,z.bottom),
            (max(0,pt.x-bounds.left),max(0,pt.y-bounds.top),rect.right,rect.bottom))
# PrintWindow renders only the target client into a private, top-down DIB.
# Never use a screen DC or copy pixels from the desktop.
gdi=c.windll.gdi32
memory_dc=bind(gdi,'CreateCompatibleDC',w.HDC,w.HDC)
delete_dc=bind(gdi,'DeleteDC',w.BOOL,w.HDC)
dib=bind(gdi,'CreateDIBSection',w.HANDLE,w.HDC,c.c_void_p,w.UINT,c.POINTER(c.c_void_p),w.HANDLE,w.DWORD)
select=bind(gdi,'SelectObject',w.HANDLE,w.HDC,w.HANDLE)
delete_object=bind(gdi,'DeleteObject',w.BOOL,w.HANDLE)
render=bind(c.WinDLL('user32',use_last_error=True),'PrintWindow',w.BOOL,w.HWND,w.HDC,w.UINT)

def print_client(hwnd,width,height):
    import struct
    if min(width,height)<1 or width*height>33554432:
        raise ValueError('Invalid client size')
    header=struct.pack('<IiiHH6I',40,width,-height,1,32,0,0,0,0,0,0)
    dc=memory_dc(None)
    if not dc:raise OSError('CreateCompatibleDC')
    bitmap=old=None
    try:
        bits=c.c_void_p()
        bitmap=dib(dc,header,0,c.byref(bits),None,0)
        if not bitmap or not bits.value:raise OSError('CreateDIBSection')
        old=select(dc,bitmap)
        if not old:raise OSError('SelectObject')
        c.set_last_error(0)
        if not render(hwnd,dc,3):  # PW_CLIENTONLY | PW_RENDERFULLCONTENT
            code=c.get_last_error()
            if code:raise c.WinError(code)
            raise OSError('PrintWindow failed')
        gdi.GdiFlush()
        data=(c.c_ubyte*(width*height*4)).from_address(bits.value)
        return np.ctypeslib.as_array(data).reshape(height,width,4).copy()
    finally:
        if old:select(dc,old)
        delete_dc(dc)
        if bitmap:delete_object(bitmap)

class WindowFeed:
    def __init__(self):
        self.profile=capture_profile(sys.getwindowsversion().build)
        self.settlement_observer=None
        self.ctrl=None;self.handle=None;self.capture=None;self.packet=None;self.geometry=None
        self.serial=0;self.error=None;self.previous=0;self.event=threading.Event()
    def stop(self):
        self.handle=None;self.serial+=1;self.packet=None;self.previous=0;self.geometry=None
        ctrl=self.ctrl;self.ctrl=None;self.error=None
        if ctrl and self.profile!='print_window':
            try:ctrl.stop()
            except Exception:pass
        self.capture=None
    def attach(self,hwnd,fixture=False):
        self.stop()
        if not hwnd or not ((pid(hwnd)==__import__('os').getpid()) if fixture else game(hwnd)):
            raise ValueError('需要游戏窗口')
        self.handle=hwnd;self.process=pid(hwnd)
        serial=self.serial
        if self.profile=='print_window':
            self.ctrl=True
            return
        capture=WindowsCapture(window_hwnd=hwnd,**capture_options(self.profile))
        @capture.event
        def on_frame_arrived(frame,control):
            now=time.monotonic()
            if self.serial!=serial or self.handle!=hwnd or now-self.previous<.048:return
            if u.IsIconic(hwnd) or pid(hwnd)!=self.process:return
            self.previous=now
            try:
                box=boxes(hwnd)
                if not box:
                    self.error='无法核对窗口物理尺寸';self.packet=None;return
                self.publish(frame.frame_buffer,box,now,serial,(frame.width,frame.height))
            except Exception as exc:self.error=type(exc).__name__
        @capture.event
        def on_closed():
            if self.serial==serial:self.error='游戏窗口已关闭';self.packet=None
        self.capture=capture
        self.ctrl=capture.start_free_threaded()

    def pump(self,release):
        # PrintWindow is synchronous. Keep it inside the bounded connection
        # worker, including when the target hangs or the UI retires this feed.
        hwnd,serial=self.handle,self.serial
        while not release.is_set():
            now=time.monotonic()
            try:
                box=boxes(hwnd)
                if not box or u.IsIconic(hwnd) or pid(hwnd)!=self.process:
                    self.packet=None;self.error='游戏窗口已变化'
                else:
                    a=print_client(hwnd,*box[2][2:])
                    if release.is_set():return
                    if pid(hwnd)!=self.process or box!=boxes(hwnd) or u.IsIconic(hwnd):
                        self.packet=None;self.error='正在重新对齐窗口'
                    elif time.monotonic()-now>.5 or cv.meanStdDev(a)[1][:3].max()<1:
                        self.packet=None;self.error='未收到有效游戏画面'
                    else:
                        self.publish(a,box,now,serial,box[2][2:])
            except Exception as exc:
                self.error=type(exc).__name__;self.packet=None
                self.failure=capture_failure(exc)
                release.wait()
                return
            release.wait(max(.01,.1-(time.monotonic()-now)))

    def publish(self,a,box,now,serial,size):
        self.geometry=dict(frame=size,client=box[2])
        try:x,y,wid,ht,cropped=capture_region(size,box[2],a)
        except ValueError as error:
            self.error=str(error);self.packet=None;return
        self.geometry['crop']=(x,y,wid,ht)
        if a.shape[0]<y+ht or a.shape[1]<x+wid:
            self.error='捕获尺寸变化，正在重新对齐';self.packet=None;return
        b=cv.resize(a[y:y+ht,x:x+wid],(852,480),interpolation=cv.INTER_AREA if wid>1200 else cv.INTER_LINEAR)
        im=cv.cvtColor(b,cv.COLOR_BGRA2BGR)
        im[463:480,710:852]=0
        if self.serial==serial:
            original=None
            if self.settlement_observer is not None:
                try:
                    original=self.settlement_observer(now, im, a[y:y+ht,x:x+wid])
                except Exception as error:
                    self.geometry["settlementError"]=type(error).__name__
            self.error=None;self.packet=(now,im,guards(im),original,cropped);self.event.set()


# Only the Tk overlay created on this thread is configured. Keep the
# click itself (MA_NOACTIVATE, not MA_NOACTIVATEANDEAT) for buttons/drag.
_GWL_EXSTYLE = -20
_WS_EX_NOACTIVATE = 0x08000000
_WM_MOUSEACTIVATE = 0x21
_MA_NOACTIVATE = 3
_WM_NCDESTROY = 0x82
_get_style = bind(u,'GetWindowLongW',w.LONG,w.HWND,c.c_int)
_set_style = bind(u,'SetWindowLongW',w.LONG,w.HWND,c.c_int,w.LONG)
_proc = c.WINFUNCTYPE(c.c_ssize_t,w.HWND,w.UINT,w.WPARAM,w.LPARAM,c.c_size_t,c.c_size_t)
_common = c.windll.comctl32
_subclass = bind(_common,'SetWindowSubclass',w.BOOL,w.HWND,_proc,c.c_size_t,c.c_size_t)
_remove = bind(_common,'RemoveWindowSubclass',w.BOOL,w.HWND,_proc,c.c_size_t)
_default = bind(_common,'DefSubclassProc',c.c_ssize_t,w.HWND,w.UINT,w.WPARAM,w.LPARAM)

@_proc
def _overlay_message(hwnd,msg,wp,lp,token,data):
    if msg==_WM_MOUSEACTIVATE:
        return _MA_NOACTIVATE
    if msg==_WM_NCDESTROY:
        _remove(hwnd,_overlay_message,token)
    return _default(hwnd,msg,wp,lp)

def passive_overlay(hwnd):
    if not hwnd or owner(hwnd,None)!=k.GetCurrentThreadId():
        raise ValueError('Expected the local overlay window')
    flags=_get_style(hwnd,_GWL_EXSTYLE)
    if not flags & _WS_EX_NOACTIVATE:
        _set_style(hwnd,_GWL_EXSTYLE,flags | _WS_EX_NOACTIVATE)
    if not (_get_style(hwnd,_GWL_EXSTYLE) & _WS_EX_NOACTIVATE and
            _subclass(hwnd,_overlay_message,1,0)):
        raise OSError('Cannot configure passive overlay')
