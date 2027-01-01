"""Recorded layout, synthetic pixels and OCR. No personal images in the release."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from unittest.mock import patch
import numpy as np

from reader import Reader
from recognition import cards, history_panel
from recognition.evidence import StableObjects
from selection_evidence import SkillReveals

AMOUNT = "随机1件最高品质藏品的价值为1,050,000。"


def test_record():
    def pair(prefix, body, alternate=None):
        return history_panel.parse((prefix+"："+body, .95), (alternate or body, .95))

    assert pair("公共线索", AMOUNT) == ("pub",8401,1050000)
    assert pair("个人线索", "随机显示2件藏品的轮廓、品质和品类。") == ("buy",2602,None)
    assert pair("竞拍线索", "所有乙级藏品的总占格数为3格。") == ("lot",8105,3)
    assert pair("公共线索", "所有B级藏品的总价值为63,900。") == ("pub",8302,63900)
    assert pair("公共线索", AMOUNT, AMOUNT.replace("050","500")) is None
    assert pair("公共线索", AMOUNT.replace("1,050,000","？")) is None
    assert pair("公共线索", AMOUNT.replace("1,050,000","1,050,")) is None
    assert pair("未购线索", AMOUNT) is None

    frame = np.zeros((480,852,3),np.uint8)
    frame[17:39,772:803] = (5,15,185)
    frame[19:39,457:543] = (0,207,160)
    frame[84:95,495:750] = 220
    assert history_panel.mode(frame)=="record"
    second = [("公共线索："+AMOUNT,.97),(AMOUNT,.95)]
    def cropped(_, boxes):
        return second if boxes[0][0] == 487 else [("",.2),("",.2)]
    assert history_panel.scan(frame, cropped) == [("pub",8401,1050000)]
    def disagreement(_, boxes):
        return second if boxes[0][0] == 487 else [second[0],(AMOUNT.replace("050","500"),.98)]
    assert history_panel.scan(frame, disagreement) == []
    r=Reader()
    r.room=r.started=True
    r.hero=5
    r.lastRound=4
    r.final_snapshot={"cap":4100000}
    r.facts={8302:63900}
    r.book.entries["pub",2,8401]=dict(id=8401,round=2,source="pub",slot=0)
    r.current=[dict(x=0,y=0,w=1,h=1,q="A")]
    assert r.stage(frame) == "history"
    with patch.object(r,"ocr",
            return_value=[("公共线索："+AMOUNT,.97),(AMOUNT,.95)]),patch.object(
            r,"prepare",side_effect=AssertionError("obscured board")):
        assert "cap" not in r.read(frame) and 8401 not in r.facts
        assert r.final_snapshot is None
        info=r.read(frame)
        assert r.audit["historyPanel"]["recovered"]==[8401]
        assert r.facts=={8302:63900,8401:1050000} and r.p is None
        assert r.book.entries["pub",2,8401]["amount"]==1050000
        assert len(info["receipts"])==1 and len(r.current)==1
        r.read(frame)
        assert not r.audit["historyPanel"]["recovered"]
        table=frame.copy()
        table[19:39,457:543]=0
        table[19:39,577:663]=(0,207,160)
        assert history_panel.mode(table)=="table"
        r.read(table)
        assert not r.history.previous
    r.history.observe(r,[("lot",8105,3),("pub",8302,64000)])
    r.history.observe(r,[("lot",8105,3),("pub",8302,64000)])
    assert r.facts[8105]==3 and r.facts[8302]==63900
    assert r.audit["historyPanel"]["conflicts"]==[8302]
    assert len(r.book.entries)==1  # no invented rounds or ownership
    r.reset()
    assert not r.facts and not r.history.confirmed and not r.book.entries


def test_retry():
    good=[("随机1件占格最多藏品的价值为",.96),("1,050,000。",.98)]
    def retry(data):
        return cards.retry_result(None,0,8402,lambda im,b:data,{})
    assert retry(good*2)==(8402,1050000)
    assert retry(good+[good[0],("1,000,000。",.95)]) is None
    assert retry(good+[good[0],("1,050，",.95)]) is None
    def read(im,boxes):
        if tuple(boxes)==cards.retry_boxes(0):return good*2
        return [("",.1)]*len(boxes)
    r=Reader()
    for _ in range(2):
        menu=cards.observe(None,"pub",5,read,lambda *_:True,{},r.audit)
        r.phase="pub"
        r.offer_values(4,menu.offers)
    assert r.facts=={8402:1050000}
    assert cards.observe(None,"pub",5,read,lambda *_:False,{},r.audit) is None


def test_late_board():
    r=Reader()
    r.final_grid=np.zeros((300,360,3),np.uint8)
    r.final_snapshot={"cap":100}
    frame=np.zeros((480,852,3),np.uint8)
    with patch.object(r,"covered_bid",return_value=True),patch.object(r,"final_view",return_value="cached"),patch.object(
            r,"ocr",return_value=[("",0),("",0)]):
        assert r.bid(frame)=="cached"
        frame[134:150,128:148]=230
        assert r.bid(frame)!="cached" and r.final_snapshot is None
        assert r.audit["final_grid_changed"]
    tile=dict(x=0,y=0,q="Z",w=3,h=4)
    better=dict(tile,c="音像文件")
    tracker=StableObjects()
    tracker.confirmed=[tile]
    try:tracker.observe([better],revise=True)
    except ValueError:pass
    assert tracker.confirmed==[tile]
    assert tracker.observe([better],revise=True)==[better]
    assert tracker.observe([])==[better]
    skill=SkillReveals()
    skill.listed.add("音像文件")
    def read(raw):
        return skill.observe(5,4,"bid",[better],fresh=True,raw=raw).categories
    assert not read([]) and not read([better])
    assert read([better])==("音像文件",)


def test_async_history():
    from concurrent.futures import Future
    panel=history_panel.History()
    frame=np.zeros((480,852,3),np.uint8)
    frame[84:95,495:750] = 220
    rows=[("pub",8401,1050000)]
    with patch.object(history_panel._worker,"submit",side_effect=lambda *a: Future()) as submit:
        for _ in range(12):
            assert panel.poll(frame,{}) is None
        assert submit.call_count==1 and not panel.previous
        job=panel.pending[0]
        job.set_result((rows,1500))
        moved=frame.copy()
        moved[84:95,495:750]=0
        assert panel.poll(moved,{}) is None
        assert panel.pending[0]!=job
        stale=panel.pending[0]
        panel.close()
        assert stale.cancelled() and not panel.open
        assert panel.poll(frame,{}) is None
        panel.pending[0].set_result((rows,100))
        assert panel.poll(frame,{})==rows and panel.sample is None
        panel.previous=set(rows)
        assert panel.poll(frame,{}) is None
        panel.pending[0].set_result((rows,100))
        assert panel.poll(frame,{})==rows
        assert panel.poll(frame,{})==rows and submit.call_count==4


def test_history_priority():
    from concurrent.futures import Future
    panel=history_panel.History()
    frame=np.zeros((480,852,3),np.uint8)
    for y in (90,105,136,169,201,233):
        frame[y:y+10,495:740]=220
    calls=[]
    def read(_,boxes):
        calls.append(len(boxes))
        return [("公共线索：已揭示战术装备品类下全部藏品的品质与品类",.98),
                ("已揭示战术装备品类下全部藏品的品质与品类",.98),
                ("显示收藏纪念类藏品的轮廓。",.95),("念类藏品的轮廊。",.94)]
    rows=history_panel.scan(frame,read,newest=True)
    assert calls==[4] and rows==[("listed","战术装备",None),("outline","收藏纪念",None)]
    with patch.object(history_panel._worker,"submit",side_effect=lambda *a: Future()) as send:
        for quick in (True,True,False):
            assert panel.poll(frame,{}) is None
            assert send.call_args.args[-1] is quick
            panel.pending[0].set_result((rows,40))
            info={}
            assert panel.poll(frame,info)==rows and panel.sample is None
            assert bool(info.get("historyNewest"))==quick
            panel.previous=set(rows)
        panel.close()
        assert panel.quick_reads==0
    small=np.zeros_like(frame)
    small[90:100,495:650]=230
    def clipped(_, boxes):
        body="本场藏品的最高品质为Z。"
        full=body if boxes[0][2]==706 else body.replace("Z","")
        return [("公共线索："+full,.93),(body,.89)]
    assert history_panel.scan(small,clipped)==[("pub",8001,"Z")]


def test_ellen():
    from game_rules import CATS, WEALTHY
    from selection_evidence import Reveal, apply_reveals
    from valuation.service import Evidence, supported
    from valuation.bank import Bank
    cat, public = "收藏纪念", "战术装备"
    def pair(head, tail):
        return history_panel.parse((head,.91),(tail,.92))
    count = pair("收藏纪念类藏品的总数量为7件。","藏品的总数量为7件。")
    assert count == ("count", cat, 7)
    assert not pair("收藏纪念类藏品的总数量为7件。","藏品的总数量为1件。")
    assert not pair("收藏纪念类藏品的总数量为?件。","藏品的总数量为7件。")
    outline = pair("显示收藏纪念类藏品的轮廓。","念类藏品的轮廓。")
    graded = pair("显示收藏纪念类藏品的品质与品类信息。","念类藏品的品质与品类信息。")
    public_line = "已揭示战术装备品类下全部藏品的品质与品类"
    listed = pair("公共线索："+public_line,public_line)
    assert (outline,graded,listed) == (("outline",cat,None),("graded",cat,None),("listed",public,None))
    r=Reader()
    r.room=True
    r.hero=3
    rows=[count,outline,graded,listed]
    r.history.observe(r,rows)
    assert not r.history.counts
    r.history.observe(r,rows)
    assert r.history.counts == {cat:7}
    assert not r.book.entries and r.history.skills == {public}
    first=apply_reveals(r,[],Reveal())
    e=Evidence.capture("",[],{},(0,0.),reveal=first)
    assert Evidence.reveal_from_key(e.key)==first==Reveal.recorded(dict(hero=3,**first.fields()))
    b=Bank(room=WEALTHY.name)
    p=e.estimate(b,[],None,896,recover=False)
    assert supported(p) and not hasattr(b,"category_counts")
    assert ((p["source"].c[p["w"]>0]==CATS.index(cat)+1).sum(1)==7).all()
    r.disclosures.listed.update(r.history.skills)
    tiles=[dict(x=9,y=0,q="S",c=public),dict(x=11,y=0,q="Z",c=public)]
    r.audit["candidate_grid"]=tiles
    assert not apply_reveals(r,tiles,Reveal()).categories
    assert not apply_reveals(r,tiles,Reveal()).categories
    r.audit["candidate_grid"]=tiles.copy()
    proved=apply_reveals(r,tiles,Reveal())
    assert proved.points == proved.explicit == (public,)
    assert Evidence.capture("",tiles,{},(0,0.),reveal=proved).reveal == proved
    assert Reveal.recorded(dict(hero=3,**proved.fields()))==proved
    r.audit["candidate_grid"]=tiles[:1]
    assert not apply_reveals(r,tiles[:1],Reveal()).categories
    r.reset()
    assert not r.history.counts and not r.disclosures.listed


def test_fixed_outlines():
    from selection_evidence import Reveal,apply_reveals
    from valuation.service import Evidence
    r=Reader()
    r.room=True
    r.hero=12
    r.lastRound=1
    jewels="珠宝饰品"
    collection="收藏纪念"
    expected=tuple(sorted((jewels,collection)))
    tiles=[dict(x=x,y=y,w=w,h=h,c=c) for x,y,w,h,c in (
        (11,1,1,1,jewels),(1,3,3,3,collection),(2,6,1,2,collection),
        (6,6,2,2,jewels),(0,0,4,3,collection))]
    def read(grid,face,raw=None):
        r.audit=dict(portrait=face,portrait_score=.96,candidate_grid=raw if raw is not None else grid.copy())
        return apply_reveals(r,grid,Reveal())
    for _ in range(5):
        assert not read(tiles[:-1],0).explicit
    assert not read(tiles,12,tiles).explicit
    assert not read(tiles,12,tiles).explicit
    assert not read(tiles,12).explicit
    proof=read(tiles,12)
    assert proof.categories==proof.explicit==expected
    assert Reveal.recorded(dict(hero=12,**proof.fields()))==proof
    assert Evidence.capture("",tiles,{},(0,0.),reveal=proof).reveal==proof
    assert read(tiles,0).explicit==expected
    assert read(tiles[:-1],12).explicit==(jewels,)
    assert not read(tiles,2).explicit
    for hero in (1,2,3,5,7,10,None):
        r.hero=hero
        for _ in range(4):
            assert not read(tiles,hero).explicit
    r.hero=3
    r.lastRound=2
    for _ in range(3):
        proof=read(tiles,3)
    assert proof.explicit==(collection,)
    r.hero=12
    r.lastRound=1
    entries=[("outline",cat,None) for cat in (*expected,"日用服饰")]
    for _ in range(2):
        r.history.observe(r,entries)
    assert r.history.outlines==set(expected)
    for _ in range(3):
        proof=read(tiles,0)
    assert proof.explicit==expected
    partial=[dict(t,dashed=True) for t in tiles]
    for _ in range(4):
        assert not read(partial,12).explicit
    r.reset()
    assert not r.disclosures.fixed_proof and not r.history.outlines


def test_largest_skill():
    from recognition.pictures import displayed_pictures
    from item_fingerprint import Identity
    tile = dict(x=8, y=4, w=3, h=4, q="S")
    small = dict(x=2, y=1, w=1, h=2, q="S")
    identity = Identity()
    identity.boxes = [tile, small]
    args = ([tile, small], identity, [], "pub", False, {})
    assert not displayed_pictures(*args)
    assert displayed_pictures(*args, largest_skill=True) == [tile]
    identity.boxes = [small]
    assert not displayed_pictures(*args, largest_skill=True)

    body = "格最多藏品的价值为1,200,000。"
    row = ("随机1件占"+body, .90)
    entry = history_panel.parse(row, (body,.90))
    assert entry == ("largest_price",8402,1200000)
    assert not history_panel.parse(row, (body.replace("200","600"),.90))
    r = Reader()
    r.hero = 6
    for _ in range(2):
        r.history.observe(r,[entry])
    assert not r.facts
    r.hero = 4
    r.history.observe(r,[entry])
    assert not r.facts
    assert r.history.observe(r,[entry])["recovered"] == [8402]
    assert r.facts == {8402:1200000}
    assert not r.book.entries
    assert not r.history.observe(r,[entry])["recovered"]


def test_wrapped_review():
    from concurrent.futures import Future
    frame = np.zeros((480,852,3), np.uint8)
    for y, end in ((89,795),(104,552),(133,735)):
        frame[y-5:y+6,496:end] = 225
    title = "所有占格恰好为6格的藏品，其平均单件价值为"
    body = "随机显示5件藏品的品质和品类。"
    def read(_, boxes):
        if boxes[0][1] == 94:
            assert 552 < boxes[0][2] < 600
            return [("338,500。", .95)] * 2
        return [("公共线索："+title,.98),(title,.99),("个人线索："+body,.89),(body,.89)]
    rows = history_panel.scan(frame,read,indexed=True)
    assert rows == {0:("pub",8519,338500), 2:("buy",2705,None)}
    r = Reader()
    r.room=r.started=True
    r.lastRound=2
    for _ in range(2):
        r.record(8519, 338000, ("pub",1))
    panel = r.history
    with patch.object(history_panel._worker,"submit",side_effect=lambda *a: Future()) as submit:
        for data in ({2:rows[2]}, {2:rows[2]}, rows, rows):
            assert panel.poll(frame,{}) is None
            panel.pending[0].set_result((data,10))
            status=panel.observe(r,panel.poll(frame,{}))
        assert submit.call_args.args[2] == {2:rows[2]}
        assert status["verified"]==2 and status["recovered"]==[8519]
        assert r.facts=={8519:338500}
        assert r.book.entries["pub",1,8519]["amount"]==338500
        assert panel.poll(frame,{})==list(rows.values()) and submit.call_count==4
        moved=frame.copy()
        moved[100:107,512:535]=0
        assert panel.poll(moved,{}) is None and not panel.known and not panel.previous
        panel.close()
        assert not panel.changes


if __name__=="__main__":
    test_wrapped_review()
    test_largest_skill()
    test_fixed_outlines()
    test_ellen()
    test_history_priority()
    test_async_history()
    test_record()
    test_retry()
    test_late_board()
    print("PASS history OCR, ownership, conflicts, live retry, delayed board and reset")
