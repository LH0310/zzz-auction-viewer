"""Whole-group receipts and first-pass latency safeguards."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from box_stream import Stream
from game_rules import GRADES, CATS, CARDS
from reader import Reader
from selection_evidence import Reveal, CompleteReveals, apply_reveals
from valuation.service import Evidence, canonical_facts
from valuation.conditioned import Price


def test_reveals():
    for i, q in enumerate(GRADES):
        entries = {("buy", 2, 3001+i): {}}
        t = dict(x=0, y=0, w=1, h=1, q=q)
        tiles = [t, dict(t, x=2)]
        c = CompleteReveals()
        c.observe(entries, tiles, tiles, True)
        c.observe(entries, tiles, tiles, True)
        assert not c.counts()
        c.observe(entries, tiles, tiles.copy(), True)
        assert c.counts() == {8202+i: 2}
        c.observe(entries, tiles, [], True)
        assert c.counts() == {8202+i: 2}
        c.observe(entries, tiles, tiles+[dict(t, x=4)], True)
        assert not c.counts()
        for bad in ([], [dict(t, dashed=True)], [dict(t, region=True)], [t,t], [dict(q=q)]):
            for _ in range(2):
                c.observe(entries, bad, bad.copy(), True)
            assert not c.counts()
    r = Reader()
    r.room = True
    r.book.entries["buy",2,3005] = {}
    for _ in range(2):
        r.audit = dict(candidate_grid=[t])
        apply_reveals(r,[t],Reveal())
    assert r.facts == {8206:1}
    for _ in range(2):
        r.record(8206,1,("pub",2))
    r.refresh_grid()
    assert r.facts == {8206:1} and r.received[8206] == ("pub",2)
    r.reset()
    assert not r.facts and not r.complete.proved
    c = CompleteReveals()
    for _ in range(2):
        c.observe({("buy",1,1001):{},("lot",1,1002):{}},[t],[t],True)
    assert c.counts(True)[8201] == c.counts(True)[8206] == 1
    assert c.counts(True)[8205] == 0
    for k in range(7001,7007):
        name = CATS[CARDS[k]["args"][1]-1]
        tile = dict(t, c=name)
        del tile["q"]
        for _ in range(2):
            c.observe({("lot",1,k):{}}, [tile], [tile], True)
        assert c.categories() == (name,)
        tag = Reveal.recorded(dict(hero=1, complete_reveals=[k], skill_categories=[name]))
        assert Evidence.capture("",[tile],{},(0,0),reveal=tag).reveal.explicit == (name,)
    for k in (2001,14001,15001,16001):
        for _ in range(2):
            c.observe({("buy",1,k):{}}, [t], [t], True)
        assert not c.counts() and not c.categories()
    assert canonical_facts({8105:1,8001:"Z"},[t]) == ((8206,1),)
    assert canonical_facts({8105:2},[t]) == ((8105,2),)
    f = {8201:10,8202:1,8203:2,8204:3,8205:3}
    assert canonical_facts(f,[]) == canonical_facts(f | {8206:1,8001:"Z"},[])


def test_progressive_receipt():
    from game_rules import VENUES
    from valuation.bank import Bank
    from valuation.service import supported
    from valuation.disclosure import category_mask

    cat = CATS[2]
    tile = dict(x=0, y=0, w=1, h=1, q="C", c=cat)
    tracker = Reader()
    tracker.room = True
    tracker.hero = 2
    tracker.phase = "pub"
    tracker.epoch = ("pub", 1)
    tracker.clue = 5004
    tracker.audit = dict(picture_category=cat)
    tracker.book.entries["pub", 1, 5004] = dict(marks=[dict(c=CATS[0])])
    # A progressive skill covers C, while the picture can include S.
    extra = dict(x=1, y=0, w=1, h=1, q="S", c=CATS[4])
    try:
        tracker.skill.observe_tiles([tile], 1, {}, [extra])
    except ValueError:
        pass
    tracker.skill.observe_tiles([tile], 1, {}, [extra])
    assert tracker.skill.measured == [tile, extra]
    tracker.reveal_grid = tracker.skill.measured
    for _ in range(2):
        assert not apply_reveals(tracker, [tile], Reveal()).explicit
    tracker.audit = {}
    tracker.reveal_grid = [tile]
    tag = apply_reveals(tracker, [tile], Reveal())
    assert tag.explicit == (cat,)
    assert Reveal.recorded(dict(hero=2, **tag.fields())) == tag
    assert 1001 in tag.fields([1001])["complete_reveals"]
    # Quality coverage is independent of a directly observed category.
    e = Evidence.capture("C", [tile], {}, (0, 0), reveal=tag)
    assert e.reveal == tag
    assert e.key != Evidence.capture("C", [tile], {}, (0, 0)).key
    for room in VENUES:
        p = e.estimate(Bank(room=room), (), None, samples=128)
        assert supported(p) and p["completeCategories"] == (cat,)
        assert category_mask((cat,), p["source"], [tile])[p["w"] > 0].all()
    with patch.object(Evidence, "_estimate", return_value=None) as estimate:
        assert e.estimate(Bank(room=room), (), None) is None
        assert all(call.args[0].layout.complete_categories == {cat}
                   for call in estimate.call_args_list)
    # A second category disagreement invalidates the receipt's target.
    tracker.audit = dict(picture_category=CATS[0])
    assert not apply_reveals(tracker, [tile], Reveal()).explicit

    # An independently locked icon may supply a category for a fresh outline.
    tracker.reset()
    tracker.room = True
    raw = dict(x=0, y=0, w=1, h=1, q="S")
    tracker.identity.locked[0, 0, 1, 1] = (1, 1., 1.)
    tracker.book.entries["lot", 1, 7003] = {}
    tiles, _ = tracker.identity.apply([raw])
    for _ in range(2):
        tracker.reveal_grid = [raw]
        tag = apply_reveals(tracker, tiles, Reveal())
    assert tag.explicit == (CATS[4],)


def test_budget():
    s = SimpleNamespace(workers=12, target=1, slow=0, changed=0, bidding=True,
                        last_spike=0, plan=None, adaptive=True, cool_until=0)
    with patch("box_stream.time.monotonic", side_effect=range(1,24)):
        for _ in range(8):
            Stream.latency(s,.095)
        assert s.target == 12
        for _ in range(10):
            Stream.latency(s,.22)
        assert s.target == 1
    p = Price.__new__(Price)
    prev = np.random.default_rng(7).random(90000)
    p.table = {():prev}
    p.memory = 0
    opts = [(0,i,.1) for i in (0,17,32769,70000)]
    p.blocks = [opts]
    ref = np.zeros(100001)
    for _, price, pr in opts:
        n = min(len(ref)-price,len(prev))
        ref[price:price+n] += prev[:n]*pr
    assert np.array_equal(p.extend((0,),100000),ref)


def test_unmatched_public_picture():
    # A missing icon ID must not turn eight public pictures into an exact
    # count of seven. Neither the end screen nor a guessed item ID is used.
    r = Reader()
    r.hero, r.room, r.phase, r.lastRound = 11, True, "pub", 1
    r.epoch, r.clue, r.phase_base = ("pub", 1), 5004, []
    r.book.entries["pub",1,5004] = {}
    cat = "战术装备"
    board = [dict(x=5,y=0,q="S",c=cat,w=3,h=2),dict(x=8,y=0,q="A",w=2,h=2)]
    def read(fresh=True):
        if fresh:
            r.reveal_grid = list(board)
        r.audit = dict(picture_category=cat, visible_pictures=dict(candidates=2))
        actual = list(board)
        return apply_reveals(r, actual, Reveal()), actual
    assert not read()[0].explicit
    assert not read(False)[0].explicit
    read()
    tag, tiles = read()
    assert tag.explicit == (cat,) and tiles[1]["c"] == cat and "itemId" not in tiles[1]
    assert "c" not in board[1]
    board[1] = dict(board[1], c="收藏纪念")
    assert not read()[0].explicit


def test_category_picture_receipt():
    r = Reader()
    r.hero, r.room, r.phase, r.lastRound = 9, True, "bid", 4
    cat = "收藏纪念"
    r.tiles = [dict(x=7,y=2,q="S",c=cat,w=3,h=4,itemId=17),
               dict(x=2,y=5,q="A",c=cat,w=1,h=2,itemId=58),
               dict(x=3,y=3,q="S",c=cat,w=4,h=3),
               dict(x=11,y=2,q="B",c="工业物资")]
    key = ("buy",3,5004)
    r.book.entries[key] = dict(id=5004,source="buy",round=3,slot=1,
                               pictureCategory=cat,marks=r.tiles[2:3])
    r.p = dict(q=[1,2,3,4],completeCategories=[cat])
    r.feedback.observe(r,r.p.copy(),str)
    row = r.feedback.rows[key]
    assert row["partial"] and len(row["matches"])==3 and "图鉴 2/3" in row["detail"]
    r.tiles[2]["itemId"] = 5
    r.feedback.observe(r,r.p.copy(),str)
    row = r.feedback.rows[key]
    assert row["applied"] and not row["partial"] and "图鉴 3/3" in row["detail"]
    assert all(cat in label for label in row["matches"])


if __name__ == "__main__":
    test_category_picture_receipt()
    test_unmatched_public_picture()
    test_reveals()
    test_progressive_receipt()
    test_budget()
    print("PASS complete reveals, duplicate facts, latency and coefficient parity")
