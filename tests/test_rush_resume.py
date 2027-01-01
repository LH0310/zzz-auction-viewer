"""A rush changes future decisions, not observations already paid for."""
from copy import deepcopy

from box_stream import Routes, resume_quotes, publish_quotes, signature
from decision.information import quote
from game_rules import PUBLIC, NEWCOMER_RULES, WEALTHY
from decision.opponents import Ledger
from valuation.bank import Bank
from valuation.service import Evidence


def test_transition():
    sig = signature(dict(solver="layout"))
    ids = (8515, 14002, 2103)
    old = (3, ids, (1., .5, .75), 40000, "buy")
    now = (3, ids, (1., .5, 0.), 40000, "buy")
    def batch(x):
        return {k:(5000, "old", dict(pairedDelta=5000, _rushDelta=x,
                    endings=[dict(end=3,probability=.25,delta=round(x)),
                             dict(end=4,probability=.75,delta=6000)])) for k in ids}
    routes = Routes(sig, WEALTHY.name, None)
    routes.reset_menu(old)
    routes.quotes[sig] = [batch(x) for x in (-500,1200,2000,2200)]
    prior = routes.quotes
    routes.reset_menu(None)
    assert not routes.quotes
    routes.reset_menu(now)
    assert routes.resumed[sig] == 4 and prior[sig][0][8515][2]["pairedDelta"] == 5000
    rows = routes.quotes[sig]
    box = {}
    assert not publish_quotes(box,now,rows[:2]) and not box
    prices = publish_quotes(box,now,rows)
    assert all(v[0]==1225 and v[3]==[-500,1200,2000,2200] for v in prices.values())
    assert prices[8515][2]["endings"] == [dict(end=3,probability=1.,delta=1225,batches=4)]
    routes.reset_menu(None)
    routes.reset_menu(now)
    assert len(routes.quotes[sig]) == 4
    for changed in [(2,*now[1:]), (3,ids[::-1],*now[2:]), (*now[:3],0,"buy"),
                    (*now[:4],"lot"), (3,ids,(1.,.5,.1),40000,"buy")]:
        assert not resume_quotes(old,changed,prior)
    routes = Routes(sig, WEALTHY.name, None)
    routes.reset_menu(now)
    assert not routes.quotes


def test_same_draw():
    for rules in (PUBLIC, NEWCOMER_RULES, WEALTHY):
        compare_draws(rules)


def compare_draws(rules):
    bank = Bank(room=rules.name)
    market = Ledger(rules).before('')
    e = Evidence.capture("",[],{},(0,0.))
    ids = (8515,14002,2103,8205,2601)
    old = (2, ids, (1.,.55,.8), 0, "buy")
    new = (2, ids, (1.,0.,0.), 0, "buy")
    def prices(p,menu,seed):
        p.update(_paired=True,_drawSeed=seed,_menuPhase="buy")
        out={}
        for k in ids:
            cap,why=quote(bank,k,p,2,menu[2],0)
            out[k]=(cap,why,p.get("_precision",{}).get(k))
        return out
    before, direct = [], []
    for seed in range(4):
        p=e.estimate(bank,(),market,224,seed=259831+7919*seed)
        before.append(prices(deepcopy(p),old,seed))
        direct.append(prices(p,new,seed))
    projected=resume_quotes(old,new,{0:before})[0]
    a,b=[publish_quotes({},new,rows) for rows in (projected,direct)]
    assert a.keys()==b.keys()==set(ids)
    for k in ids:
        assert a[k][0]==b[k][0] and a[k][3]==b[k][3]
        assert a[k][2]["batchSE"]==b[k][2]["batchSE"]
        assert "_rushDelta" not in a[k][2]



def test_grid_pause():
    import time
    from unittest.mock import patch
    from box_stream import Stream
    from reader import Reader
    from refine import suspend_grid, resume_grid

    r=Reader()
    with patch("box_stream.threading.Thread.start"):
        stream=r.stream=Stream(2)
    r.room=r.started=True
    r.lastRound=r.hero=2
    r.phase="buy"
    r.venue=r.bank.room
    r.skill.closed="CB"
    r.facts={8302:131250}
    r.tiles=[dict(x=0,y=0,w=2,h=1,q="C"),dict(x=2,y=0,w=1,h=2,q="B")]
    r.skill.confirmed=r.tiles
    ev=Evidence.capture("CB",r.tiles,r.facts,(0,0.))
    r.key=ev.key
    r.continuation_scope=(r.venue,r.hero,r.lastRound,r.key)
    r.transition_until=time.monotonic()+15
    menu=(2,(8206,2306),(1.,.58,.7),8000,"buy")
    post=dict(ess=100,layouts=50,solver="conditional",_purchase=(menu,{}),_quotes={})
    stream.request_work(r,ev,signature(post),menu)
    floor=stream.floor.value
    stream.latest=(floor,dict(progress=dict(batches=46),_purchase=(menu,{})))
    r.p=post
    r.current=[]
    r.issue="等待 C 级完整轮廓"
    r.audit=dict(unstable_grid=r.issue)
    suspend_grid(r)
    assert not r.update(None).get("q") and r.key==ev.key
    r.phase="idle"
    r.issue=None
    for _ in range(30):
        r.audit={}
        view=r.bridge(None,time.monotonic())
        assert view["mode"]=="wait" and not view.get("q") and "slot" not in view
        assert r.p is None and r.key==ev.key and stream.floor.value==floor
    assert stream.request[2] is None and "_purchase" not in stream.latest[1]
    assert stream.latest[1]["progress"]["batches"]==46
    # A second failed scan must not clear the first suspended solve.
    suspend_grid(r)
    r.phase="buy"
    r.current=r.tiles
    r.audit=dict(round=2)
    saved=r.suspended_grid
    restored=resume_grid(r,ev)
    assert restored["ess"]==100 and "_purchase" not in restored and "_quotes" not in restored
    assert r.suspended_grid is None and "_purchase" in post
    # A partial bid scan can keep all the raw contours while losing IDs.
    # Never request a new solve until the independently confirmed key changes.
    r.phase="bid"
    r.p=post
    stream.request_work(r,ev,signature(post),None)
    epoch=stream.epoch.value
    stream.latest=(epoch,dict(progress=dict(batches=49)))
    r.current=r.tiles[:1]
    r.issue="正在确认新轮廓和品类"
    r.audit=dict(unstable_grid=r.issue)
    for _ in range(2):
        view=r.update(None)
        assert not view.get("q") and not view.get("cap") and r.p is None
        assert r.key==ev.key and stream.epoch.value==epoch
    r.current=r.tiles
    r.issue=None
    r.audit={}
    assert resume_grid(r,ev)["ess"]==100
    assert stream.latest[1]["progress"]["batches"]==49
    assert r.audit["grid_resumed"]
    for other in [Evidence.capture("CB",r.tiles,{8206:1},(0,0.)),
                  Evidence.capture("CB",r.tiles[:1],r.facts,(0,0.)),
                  Evidence.capture("CB",r.tiles,r.facts,(0,0.),confirmed=False)]:
        r.suspended_grid=saved
        assert resume_grid(r,other) is None
    r.suspended_grid=saved
    stream.reset()
    assert resume_grid(r,ev) is None


def test_suspended_transition():
    # 20261223-001950: a spurious 12x1 bar during rush was rejected,
    # leaving the verified board intact while the room changed scenes.
    import time
    import numpy as np
    from unittest.mock import patch
    from box_stream import Stream
    from presentation import PriceAxis
    from reader import Reader
    from refine import resume_grid

    r=Reader()
    with patch("box_stream.threading.Thread.start"):
        stream=r.stream=Stream(2)
    r.started=r.room=True
    r.venue,r.lastRound,r.hero,r.phase=r.bank.room,2,11,"buy"
    r.transition_until=time.monotonic()+15
    r.facts={8104:35,8402:25000}
    r.current=r.tiles=[dict(x=7,y=8,q="C",c="音像文件",w=3,h=2),dict(x=6,y=7,q="Z")]
    ev=Evidence.capture("",r.tiles,r.facts,(0,0.),confirmed=False)
    r.key=ev.key
    r.continuation_scope=r.venue,r.hero,r.lastRound,r.key
    post=dict(v=np.array([7000000,8200000,9000000]),w=np.array([.2,.5,.3]),
              q=[7000000,8200000,8200000,9000000],ess=120,layouts=30,
              progress=dict(batches=42),_purchase=("expired",{}))
    PriceAxis.prepare(post,None)
    r.p=post
    stream.request_work(r,ev,signature(post),None)
    epoch=stream.epoch.value
    stream.latest=(epoch,post)
    r.issue='尺寸与物品表不符，重新读取轮廓'
    r.audit=dict(unstable_grid=r.issue)
    r.update(None)
    assert r.p is None and r.suspended_grid
    r.phase='idle'
    r.issue=None
    with patch.object(r,'update',side_effect=AssertionError("idle re-solve")):
        for _ in range(30):
            r.audit={}
            view=r.bridge(None,time.monotonic())
            assert view['q']==post['q'] and view['readOnly'] and view['progress']['batches']==42
            assert not set(view).intersection({'slot','cards','cap','_purchase','risk'})
            assert r.p is r.box is None and r.suspended_grid and stream.epoch.value==epoch
        r.current=r.tiles[:1]
        assert not r.bridge(None,time.monotonic()).get('q')
        r.current=r.tiles
        r.facts[8104]=36
        assert r.bridge(None,time.monotonic()) is None
        r.facts[8104]=35
    r.phase='buy'
    r.audit={}
    assert resume_grid(r,ev)['q']==post['q']


if __name__=="__main__":
    test_suspended_transition()
    test_grid_pause()
    test_transition()
    test_same_draw()
    print("PASS rush carry, immediate policy, cross-fit counts and independent batch errors")
