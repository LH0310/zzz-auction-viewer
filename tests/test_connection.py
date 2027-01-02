"""Offline capture compatibility tests. Run with PYTHONPATH=app."""
import json
from desktop_core import CaptureSession, capture_options, capture_profile, capture_failure


def test_capture():
    assert capture_options(capture_profile(26100)) == dict(cursor_capture=False, minimum_update_interval=55)
    assert capture_options(capture_profile(22631)) == dict(cursor_capture=False, minimum_update_interval=None)
    assert capture_options(capture_profile(18362)) == dict(cursor_capture=None, minimum_update_interval=None)
    assert capture_failure(Exception('Failed to convert item to GraphicsCaptureItem'))['reason']=='capture_item'
    profiles=[]
    class Stream:
        ctrl=packet=error=None
        def attach(self,hwnd):
            profiles.append(self.profile)
            assert hwnd==91
            if self.profile=='limited':raise Exception('minimum update interval unsupported /private/player')
            if self.profile=='no_interval':raise Exception('cursor unsupported')
            self.ctrl=True
            self.packet=hwnd
        def stop(self):
            self.ctrl=None
    session=CaptureSession(Stream,26100)
    try:
        for i in range(3):
            session.poll(91,i)
            assert session.starting[2].wait(2)
            assert session.poll(91,i+.1)==(i==2)
        assert profiles==['limited','no_interval','default']
        assert session.packet==91 and session.error is None
        for _ in range(10):
            session.failed(capture_failure(Exception('0x80070005 /private/player')))
        assert len(session.failures)==5
        assert [f['reason'] for f in session.failures[:3]]==['interval','cursor','access_denied']
        assert 'player' not in json.dumps(session.failures)
    finally:
        session.stop()


if __name__=='__main__':
    test_capture()


def test_version_channels():
    import pytest
    from viewer_version import BUILD, VERSION, JOURNAL_VERSION, display_version, identity
    assert VERSION == f'v{BUILD}' and JOURNAL_VERSION == f'{BUILD}.0'
    assert display_version(None, 141) == 'dev-141'
    for build in (141, 142):
        assert display_version('v1.0.0', build) == 'v1.0.0'
    for invalid in ('v139', '1.0.0', 'v1.01.0', 'v1.0', 'v1.0.0/..'):
        with pytest.raises(ValueError):
            display_version(invalid, BUILD)
    assert identity()['build'] == BUILD


def test_capture_item_compatibility():
    import threading
    profiles=[]
    stopped=threading.Event()
    class Stream:
        ctrl=packet=error=None
        def attach(self,hwnd):
            profiles.append(self.profile)
            if self.profile!='print_window':
                raise Exception('Failed to convert item to GraphicsCaptureItem')
            self.ctrl=True
        def pump(self,release):
            self.packet=91
            self.event.set()
            release.wait()
        def stop(self):
            if self.ctrl:stopped.set()
    session=CaptureSession(Stream,19045)
    try:
        for i in range(3):
            session.poll(91,i)
            assert session.starting[2].wait(2)
            assert session.poll(91,i+.1)==(i==2)
        assert profiles==['no_interval','default','print_window']
        assert session.event.wait(2) and session.packet==91
        session.failed(dict(reason='frame_error'))
        assert session.profile=='default'
    finally:
        session.stop()
    assert stopped.wait(2)
    exc=Exception('GraphicsCaptureItem')
    exc.hresult=-2147024891
    session.failed(capture_failure(exc))
    assert session.profile=='default' and session.failures[-1]['reason']=='access_denied'


def test_print_window_client():
    import sys
    if sys.platform!='win32':
        import pytest
        pytest.skip('Requires a Windows desktop')
    import tkinter as tk
    import time
    from window_scale import initialize
    from native_capture import WindowFeed,ancestor
    assert initialize()
    root=tk.Tk()
    root.geometry('1600x900')
    root.configure(bg='blue')
    tile=tk.Frame(root,bg='red')
    tile.place(x=0,y=0,width=800,height=450)
    root.update()
    hwnd=ancestor(root.winfo_id(),2)
    class Fixture(WindowFeed):
        def attach(self,hwnd):
            super().attach(hwnd,fixture=True)
    session=CaptureSession(Fixture,19045)
    session.profile='print_window'
    try:
        session.poll(hwnd,time.monotonic())
        end=time.monotonic()+5
        while time.monotonic()<end and session.packet is None:
            root.update()
            session.poll(hwnd,time.monotonic())
            time.sleep(.01)
        assert session.packet is not None,(session.error,session.failures)
        im=session.packet[1]
        assert im.shape==(480,852,3)
        assert tuple(im[100,100])==(0,0,255)
        assert tuple(im[360,600])==(255,0,0)
        tile.configure(bg='blue')
        end=time.monotonic()+2
        while time.monotonic()<end and session.packet:
            root.update()
            time.sleep(.01)
        assert session.packet is None and session.current.error=='未收到有效游戏画面'
    finally:
        session.stop()
        root.destroy()
        for job in session.jobs:
            job.join(2)
            assert not job.is_alive()


def test_letterbox_region():
    import numpy as np
    from desktop_core import capture_region
    for frame,client,expected in [
        ((2560,1600),(0,0,2560,1600),(0,80,2560,1440)),
        ((1920,1200),(0,0,1280,800),(0,60,1920,1080)),
        ((1296,839),(8,31,1280,800),(8,71,1280,720)),
        ((1280,800),(8,31,1280,800),(0,40,1280,720)),
        ((1920,1080),(0,0,1920,1080),(0,0,1920,1080)),
        ((1296,759),(8,31,1280,720),(8,31,1280,720)),
        ((1024,768),(0,0,1024,768),(0,96,1024,576)),
        ((3000,2000),(0,0,3000,2000),(0,156,3000,1688)),
        ((3440,1440),(0,0,3440,1440),(440,0,2560,1440)),
        ((5120,1440),(0,0,5120,1440),(1280,0,2560,1440)),
        ((2561,1080),(0,0,2561,1080),(320,0,1920,1080)),
    ]:
        a=np.zeros((frame[1],frame[0],4),np.uint8)
        x,y,w,h=expected
        a[y:y+h,x:x+w]=100
        assert capture_region(frame,client,a)==(*expected,abs(w/h-client[2]/client[3])>.01)


def test_reject_stale_or_unsupported_crop():
    import pytest
    import numpy as np
    from desktop_core import capture_region
    for frame,client in [((1920,1080),(0,0,1920,1200)), ((1024,768),(0,0,1024,768)),
                         ((480,300),(0,0,480,300)), ((2560,1080),(0,0,2560,1080))]:
        with pytest.raises(ValueError):
            capture_region(frame,client,np.full((frame[1],frame[0],4),128,np.uint8))
    a=np.zeros((800,1280,4),np.uint8)
    for start in (800,0,80):
        a.fill(0)
        a[start:start+720]=150
        with pytest.raises(ValueError):
            capture_region((1280,800),(0,0,1280,800),a)


def test_grid_alignment():
    import numpy as np
    from desktop_core import grid_aligned
    a=np.zeros((480,852,3),np.uint8)
    assert not grid_aligned(a)
    grid=a[105:405,118:478]
    grid[::30]=100
    grid[:,::30]=100
    assert grid_aligned(a)
    for axis in (0,1):
        assert not grid_aligned(np.roll(a,9,axis=axis))

    # Solid contents without interior lines still have an aligned frame.
    grid[:]=100
    assert grid_aligned(a)
    assert not grid_aligned(np.roll(a,8,axis=1))
    assert not grid_aligned(np.random.default_rng(7).integers(256,size=a.shape,dtype=np.uint8))
