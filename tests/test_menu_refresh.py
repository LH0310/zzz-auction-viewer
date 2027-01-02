from types import SimpleNamespace

import numpy as np

from desktop_core import guards, guard_view
from recognition.fields import price_pair
from decision.rush import market_compare
from decision.hourly import Rate
from game_rules import WEALTHY


def test_high_lot_price():
    for n in (105000,140000):
        a,b=(f"{n:,}",.99),(str(n),.93)
        assert price_pair(a,b,lot=True)==n
        assert price_pair(a,b) is None
        assert price_pair(a,("40,000",.99),lot=True) is None
        assert price_pair(b,b,lot=True) is None
    assert price_pair(("1,140,000",.99),("1,140,000",.99),lot=True) is None


def test_old_menu_keeps_only_reference_values():
    a=np.zeros((480,852,3),np.uint8)
    g=guards(a)
    d=dict(phase="buy",slot=2,mode="go",cards=[dict(budget=n,fee=6000,gain=n-6000) for n in (0,8000,5000)])
    v=guard_view(d,g,g,.8)
    assert v["readOnly"] and v["quickQuote"]["caps"]==[0,8000,5000]
    assert not {"slot","cards","rush","buyOptions","lotPriority"} & v.keys()
    assert "quickQuote" not in guard_view(d,g,g,1.9)
    a[110:120,600:624]=255
    assert "quickQuote" not in guard_view(d,g,guards(a),.9)
    a[18:25,470:480]=255
    assert guard_view(d,g,guards(a),.9)["title"]=="核对当前阶段"


def test_rush_option_reuses_paths(monkeypatch):
    calls=[]
    def rollout(p,stage,cash,opening,shock,predicted,price,spent):
        calls.append(stage)
        return [price-stage*50000+shock*3000]+[price*0]*4
    monkeypatch.setattr("decision.strategies.rollout",rollout)
    p=dict(room=WEALTHY.name,ess=80,opponents=SimpleNamespace(rules=WEALTHY,summary=lambda:{}))
    a=np.arange(80,dtype=float)
    stop=np.zeros((80,2),bool)
    stop[::5,0]=True
    stop[::3,1]=True
    for rate in (None,Rate(200,10,25,12)):
        for rd in (2,3):
            args=(p,rd,300000,6000,10000000,[1,.7,.8],stop,a,30,a,a,a)
            cache=[]
            market_compare(*args,59279,False,rate,rescore=cache)
            n=len(calls)
            result=cache[0](40311)
            assert len(calls)==n
            assert result==market_compare(*args,40311,False,rate)
