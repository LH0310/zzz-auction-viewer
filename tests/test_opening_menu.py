"""Paired hand parity and stable early choices on the original card slots."""
from types import SimpleNamespace
import numpy as np
from alerts import Tracker
from decision.menu import MenuAdvice
from decision.random_clues import joint_categories
from hud import paint


def original_hands(live, seed, draw):
    rng = np.random.default_rng(seed)
    count = live.sum(1)
    k = min(int(count.max()), draw)
    repeats = 2*max(4,(int(count.max())+k-1)//k)
    col = np.arange(len(live))[:,None,None]
    offsets = count[:, None, None] * np.arange(repeats)[None, :, None] // repeats
    rank = (offsets + np.arange(k)) % np.maximum(1, count[:, None, None])
    orders = [np.where(live,rng.random(live.shape),2.).argsort(axis=1) for _ in range(2)]
    return np.concatenate([orders[i][col,rank[:,i::2]] for i in range(2)], axis=1)


def test_hands():
    # A 896-layout, twelve-variant opening used to miss the 8 MiB cache.
    n=896*12
    rng=np.random.default_rng(71)
    live=rng.random((n,53))>.18
    live[0]=True
    live[1]=False
    post=dict(w=np.ones(n)/n,v=np.arange(n)+1000000,source=SimpleNamespace(),ess=n,
              _paired=True,_drawSeed=3000001,_ceiling_payoffs={1:True})
    signal=rng.integers(0,5,live.shape)
    utility=rng.random((2,n))
    def run(draw):
        result=joint_categories(post,live,None,draw,np.arange(n)%3,utility,
                                np.arange(n)//12%4,signal=signal)
        saved=post["_hand_indices"]
        assert saved[1].nbytes<2**21
        assert np.array_equal(saved[1],original_hands(live,post["_drawSeed"],draw))
        return saved,result
    a,first=run(4)
    b,second=run(4)
    assert first==second and a is b
    c,_=run(3)
    assert c[4] is a[4]
    live[1,0]=True
    d,_=run(3)
    assert d[4] is not c[4]
    post["_drawSeed"]+=1
    e,_=run(3)
    assert e[4] is not d[4]


def test_options():
    adv=MenuAdvice()
    def run(n, rev=False, seconds=18, evidence="a", price=6000, phase="buy"):
        values=[21000,20000]
        if rev:values.reverse()
        cards=[dict(slot=i,name=str(i),fee=price,gain=0,batchCaps=[v-4000,v+4000]*(n//2))
               for i,v in zip((1,3),values)]
        cards.insert(1,dict(name="2",slot=2,fee=price,gain=None,dominated=True))
        return adv.apply(dict(mode="read",match=1,phase=phase,round=1,
                              cards=cards,menuSeconds=seconds),evidence,1)
    assert not run(6).get("buyOptions")
    assert not run(6).get("buyOptions")
    view=run(8,True)
    assert view["buyOptions"]==[1,3] and "slot" not in view
    assert run(10)["title"]==view["title"]
    for expanded in (False,True):
        paint(view,1,expanded=expanded)
    sound=Tracker()
    assert sound.observe(view,1,True)=="buy"
    final=run(12,True,4)
    assert final["slot"]==3 and not sound.observe(final,2,True)
    assert not run(12,seconds=0).get("buyOptions")
    run(6)
    assert not run(8,evidence="b").get("buyOptions")
    assert not run(10,evidence="b",price=19500).get("buyOptions")
    assert not run(10,phase="lot").get("buyOptions")


def test_second_purchase():
    from reader import Reader
    from decision.menu import second_purchase, quote_ids
    from refine import Refinement
    from game_rules import WEALTHY
    from receipts import Receipts

    # First-round S-area receipt. The other offers remain in slots 2 and 3.
    rows=[(8104,None,True), (2205,6000,False), (2601,6000,False)]
    book=Receipts()
    r=SimpleNamespace(phase="buy",lastRound=1,hero=11,rules=WEALTHY,book=book,
                      facts={8104:35},grid_disputed=False,issue=None,tiles=[],audit={},
                      reach=(1.,.6,.7),spent=6000,bank=None,key=("test",),stream=True,
                      menu_advice=MenuAdvice(),room=True,duplicates=set(),
                      received={8104:("buy",1)},refiner=Refinement())
    assert not second_purchase(r,1,rows,6000)
    book.confirm(("buy",1),8104,35)
    assert second_purchase(r,1,rows,6000)
    assert not second_purchase(r,2,rows,6000)
    assert not second_purchase(r,1,rows,None)
    assert not second_purchase(r,1,rows,12000)
    assert not second_purchase(r,1,rows[:2]+[(2601,None,True)],6000)
    assert not second_purchase(r,1,rows[:2]+[(2601,None,False)],6000)
    r.hero=3
    assert not second_purchase(r,1,rows,6000)
    r.hero=11
    r.audit=dict(second_purchase=True,offers=[dict(id=k,price=p,given=g) for k,p,g in rows])
    assert quote_ids("buy",rows)==(2205,2601)
    r.p=dict(seen=[8104],ess=200,layouts=100)
    r.issue="hold"
    r.refiner.poll(r,r.p,r.key,None)
    r.issue=None
    assert r.refiner.menu==(1,(2205,2601),r.reach,6000,"buy")
    prices={k:(v,"test",None,[v]*6) for k,v in ((2205,500),(2601,12500))}
    r.box=dict(_purchase=(r.refiner.menu,prices))
    info=dict(phase="buy",round=1,secondPurchase=True,menuSeconds=10,q=[1,2,3,4])
    view=Reader.explain(r,Reader.choose(r,"buy",1,rows,info))
    assert view["mode"]=="go" and view["slot"]==3
    assert view["cards"][0]["purchased"] and view["cards"][2]["gain"]==6500
    assert view["lastFact"]["applied"] and "第 3 张" in view["title"]
    book.entries["buy",1,2601]=dict(count=1)
    assert not second_purchase(r,1,rows,6000)
    del book.entries["buy",1,8104]
    assert second_purchase(r,1,[(8104,6000,False),rows[1],(2601,None,True)],6000)


def test_opening_depth_and_signals():
    from box_stream import opening_depth
    e = SimpleNamespace(facts=(),tiles=(),closed="")
    assert opening_depth(e,10,.3)==2 and opening_depth(e,1,.3)==1
    assert opening_depth(e,10,1.6)==10
    e.tiles = (("x",1),)
    assert opening_depth(e,10,.3)==10
    e.facts = ((8515,100),)
    assert opening_depth(e,10,.3)==2
    # Future payoffs and observable fields can change independently.
    rng = np.random.default_rng(99)
    n = 120
    post = dict(w=np.full(n,1/n),v=np.arange(n)+5000000,source=SimpleNamespace(),
                ess=n,_paired=True,_drawSeed=3000001,_ceiling_payoffs={1:True})
    live = rng.random((n,12))>.2
    signal = rng.integers(0,15,live.shape)
    scratch = {}
    for labels in (signal,signal,signal+1):
        args = post,live,None,4,rng.integers(0,3,n),rng.random((8,n)),np.arange(n)%4
        assert joint_categories(*args,signal=labels,prepared=scratch)==joint_categories(*args,signal=labels)


if __name__=="__main__":
    test_opening_depth_and_signals()
    test_second_purchase()
    test_hands()
    test_options()
    print("PASS exact opening draws, independent confirmation, slots and single cue")
