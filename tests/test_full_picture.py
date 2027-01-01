"""Run with PYTHONPATH=app after preparing the public default resources."""
import json
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from reader import Reader
from diagnostics import Diagnostics
from clue_feedback import Feedback
from item_fingerprint import Identity
from recognition.overlays import Frames


def test_picture():
    im = np.zeros((480,852,3), np.uint8)
    grid = im[105:405,118:478]
    grid[2:88,2:88] = (168,88,38)
    grid[15:35,15:35] = 235
    grid[45:60,45:60] = 45
    box = dict(x=0,y=0,w=3,h=3,q='B')
    identity = Identity()
    with patch('item_fingerprint.ART', False), patch('item_fingerprint.atlas', side_effect=AssertionError):
        assert identity.scan(im,1,received=True) == []
        assert identity.boxes == [box] and not identity.locked
        frames = Frames()
        assert frames.update(im,[],identity,[],1,True) == [box]
        crossing = dict(x=2,y=2,w=2,h=1,q='S')
        assert not frames.update(im,[crossing],identity,[],2,True)
        grid[:] = 0
        identity.scan(im,3)
        assert not identity.boxes and not frames.update(im,[],identity,[],3,True)


def test_feedback():
    r = Reader()
    r.phase='pub'
    r.room=True
    r.audit=dict(round=1,offers=[dict(id=2001,given=True)])
    key=('pub',1,2001)
    t=dict(x=0,y=0,w=3,h=3,q='B')
    r.book.entries[key]=dict(id=2001,pictureMarks=[t])
    r.tiles=[t]
    r.p=dict(q=[1,2,3,4])
    for icons in (False, True):
        with patch('clue_feedback.ART',icons), patch('reader.ART',icons):
            view=dict(q=r.p['q'],mode='read')
            Feedback().observe(r,view,str)
            row=view['clueUpdate']
            assert row['applied'] and row['partial']
            assert ('物品 0/1' in row['detail']) == icons
            if not icons:
                assert '不按图标锁价' in r.explain(view)['reason']
                r.refresh_grid()
                assert key in r.book.entries
                r.tiles=[t]
                r.p=dict(q=[1,2,3,4])


def test_report():
    d=Diagnostics()
    r=Reader()
    r.phase='pub'
    r.clue=2001
    r.audit=dict(round=1,unstable_grid='/private/player',picture_error='secret')
    r.book.entries[('pub',1,2001)]={'name':'secret'}
    rounds=NS(active=True,reader=r,match=1)
    thread=NS(is_alive=lambda:True)
    worker=NS(thread=thread,stream=NS(error='secret',thread=thread),rounds=rounds)
    for n in range(8):
        r.current=[{}]*n
        for _ in range(2):
            d.begin()
            d.finish(rounds,dict(mode='wait',reason='secret',q=None))
    d.failed(ValueError('/private/player'))
    r.diagnostic_stage='valuation'
    d.begin()
    from threading import Event, Thread
    ready, resume = Event(), Event()
    def blocked():
        r.clue = 2003
        ready.set()
        resume.wait(3)
    worker.thread = Thread(target=blocked)
    worker.thread.start()
    try:
        assert ready.wait(1)
        data=d.report(worker,None)
        assert data['readerAlive'] and data['inFlightClue']==2003
        assert data['recent'][-1]['clue']==2001
    finally:
        resume.set()
        worker.thread.join()
    assert data['stage']=='valuation' and data['busyMs']>=0
    assert data['lastError']==dict(type='ValueError')
    assert len(data['recent'])==5 and data['recent'][-1]['frames']==2
    assert data['recent'][-1]['received'] and 'unstable_grid' in data['recent'][-1]['flags']
    assert not any(t in json.dumps(data) for t in ('secret','player','private'))
    rounds.match=2
    d.finish(rounds,{})
    assert len(d.recent)==1


def test_default_lock():
    from profile_mode import ART, STORAGE, ICON_DIR
    from item_fingerprint import ITEMS, NAMES, atlas, accept_score
    from manifest import refs
    from valuation.constraints import Slots

    assert ART and STORAGE == "AuctionTrainedDefault" and ICON_DIR.name == "trained"
    assert atlas().shape == (355,192) and refs().shape == (355,384)
    j = NAMES.index("钢盾防弹衣")
    assert ITEMS[j] == ["B","日用服饰",3,3,1350]
    t = dict(x=1,y=0,q="B",w=3,h=3)
    tracker = Identity()
    im = np.zeros((480,852,3),np.uint8)
    scores = atlas() @ atlas()[j]
    with patch("item_fingerprint.similarities", return_value=scores):
        for now in (1.,1.2):
            tracker.read(im,[t],now)
            assert not tracker.locked
        tracker.read(im,[t],1.4)
    priced, details = tracker.apply([t])
    assert details[0]["name"] == NAMES[j] and details[0]["price"] == 1350
    assert Slots(None,priced).pool(1,0,False) == (j,)
    assert not tracker.apply([dict(t,c="战术装备")])[1]
    assert not accept_score(t,(j,.98,.001))
    assert not accept_score(dict(t,w=2),(j,.98,.2))


if __name__=='__main__':
    test_default_lock()
    test_picture()
    test_feedback()
    test_report()
    print('PASS picture evidence, feedback and safe diagnostics')
