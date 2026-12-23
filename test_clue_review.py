"""Same-evidence menu transitions and conservative combined-clue recovery."""
from types import SimpleNamespace
from unittest.mock import patch
import multiprocessing as mp

import box_stream as bs
from hud import display_fields
from recognition.lot import Lot
from recognition.state import BoardState


def test_live_menu():
    shared = mp.RawArray("d", 10)
    epoch = SimpleNamespace(value=2)
    floor = SimpleNamespace(value=1)
    ev = SimpleNamespace(estimate=lambda *a, **kw: dict(ess=100, source=True))
    job = (1, ev, None, None, None, None)
    menu = (1, (2406, 2603, 7003), (1., .47, .70), 50, "lot")
    bs.publish_menu(shared, 2, menu)
    with patch.object(bs, "epoch", epoch, create=True), patch.object(bs, "_floor", floor), \
         patch.object(bs, "_live_menu", shared), patch.object(bs, "stream_part", return_value="batch"), \
         patch("decision.information.quote", return_value=(123, "ok")) as quote:
        assert bs.current_menu(2) == menu
        result, timing = bs.timed_sample(job, 1, 896)
        assert timing["quoteGeneration"] == 2 and tuple(result[1]) == menu[1]
        assert quote.call_count == 3 and quote.call_args.args[-2:] == menu[2:4]
        epoch.value = 3
        assert bs.timed_sample(job, 1, 896)[0] == ("batch", {})
        bs.publish_menu(shared, 3, menu)
        def retire(*args):
            epoch.value = 4
            return 1, "retired"
        quote.side_effect = retire
        assert bs.timed_sample(job, 1, 896)[0] == ("batch", {})
        floor.value = 4
        assert bs.timed_sample(job, 1, 896)[0] is None
        bs.publish_menu(shared, 4, None)
        assert bs.current_menu(4) is None


def test_leader():
    cards = [dict(slot=i+1, fee=p) for i, p in enumerate((4000, 5000, 10000))]
    audit = dict(lot_live=True, lot_owner_unknown=True)
    def view(**kw):
        return Lot().publish(dict(phase="lot", cards=cards, lotOffer=1, lotLimit=2, **kw), audit)
    x = view()
    assert x["lotOwnerUnknown"] and display_fields(x)["title"] == "领拍状态待确认"
    assert not any(k in x for k in ("lotOffer", "lotLimit", "slot"))
    assert view(slot=2)["lotPriority"] == 2
    assert not view(partialPrices=True).get("lotOwnerUnknown")
    cards[0]["fee"] = None
    assert not view().get("lotOwnerUnknown")
    audit["lot_lock"] = 3
    assert view()["lotPending"] == 3


def test_category_review():
    board = BoardState()
    tiles = [dict(x=x, y=1, w=1, h=1, q="S") for x in range(2)]
    def review(now, labels, receipt=2505, current=tiles):
        return board.review_categories(None, ("pub", 3, receipt), tiles, current, 1, now,
                                       lambda im, t: labels[t["x"]], {})
    cat = "收藏纪念"
    assert review(0, [cat, None]) is tiles
    assert review(.01, [cat, None]) is tiles
    assert review(.2, [cat, cat]) is tiles
    assert review(.4, [cat, None])[0]["c"] == cat and "c" not in tiles[0]
    assert review(.6, [cat, None], 2504) is tiles
    assert review(.8, [None, "invalid"], 2504) is tiles
    changed = [dict(tiles[0], w=2)]
    assert review(1, [cat, None], 2504, changed) is changed
    assert review(1.2, [cat, None], 2504, changed) is changed


def test_wrapped_acquired():
    from reader import Reader
    from recognition import cards

    head = "已揭示战术装备品类下全部藏品的品质与品"
    first = head.replace("揭示","提示")
    def page(words, given=True):
        def read(im, boxes):
            if tuple(boxes) == cards.wrapped_boxes(0):
                return words
            return [(first,.96) if b[1]==109 else ("",0.) for b in boxes]
        return cards.observe(None, "pub", 3, read, lambda *_: given, {}, {}).offers

    pair = [(head,.98),("类信息。",.92)]
    reader = Reader()
    reader.phase = "pub"
    for index in range(2):
        offers = page(pair*2)
        assert offers[0]["id"] == 5001
        reader.offer_values(3,offers)
        assert reader.disclosures.listed == ({"战术装备"} if index else set())
    assert page(pair + [(head.replace("战术装备","收藏纪念"),.99),pair[1]])[0]["id"] is None
    assert page(pair*2, False)[0]["id"] is None
    assert page([(first,.97),pair[1]]*2)[0]["id"] is None
    label = "音像文件类藏品的平均单件价值为502, 一"
    def attempt(second):
        return cards.wrapped_result(None, 0, 8512, label,
            lambda *_: [(label,.95),("000。",.95),(label,.97),(second,.99)])
    assert attempt("000。") == (8512,502000,())
    assert attempt("001。") is None
    assert attempt("00。") is None
    # A comma can look like a sentence terminator in the first two frames.
    def acquired(head, lower, other):
        def read(im, boxes):
            if tuple(boxes)==cards.wrapped_boxes(0):
                return [(label,.95),(lower,.95),(label,.97),(other,.94)]
            return [(head,.96) if b[1]==109 else ("",0.) for b in boxes]
        return cards.observe(None,"pub",9,read,lambda *_:True,{},{}).offers[0]["amount"]
    assert acquired(label.replace(", 一","。"),"700。","700。") == 502700
    assert acquired(label.replace(", 一","。"),"700。","701。") is None
    assert acquired(label.replace(", 一","。"),"","") == 502
    assert acquired(label.replace(", 一","。 一"),"700。","700。") == 502700



def test_receipt_attribution():
    from reader import Reader
    from clue_feedback import Feedback
    from receipts import Receipts
    from game_rules import CATS
    with patch('reader.RapidOCR'):
        r = Reader()
    r.phase = 'buy'
    r.epoch = ('buy',1)
    first=dict(id=2603, given=True, source="buy")
    second=dict(id=2702, given=True, source="buy")
    r.book.entries['buy',1,2603]=first
    assert r.book.active_purchase([second,first])==[second]
    r.book.entries['buy',1,2702]=second
    assert r.book.active_purchase([first,second])==[second]
    r.phase='pub'
    r.epoch=('pub',3)
    r.clue=2301
    skill=[dict(x=i,y=0,w=1,h=1,q="A",c=CATS[0]) for i in range(4)]
    public=dict(x=7,y=4,q="A",w=1,h=1)
    assert r.reveal_info(skill+[public])['reveal']['items']==[public]
    assert not r.reveal_info(skill)['reveal']['items']
    r.clue=2004
    prior=[dict(t,itemId=i) for i,t in enumerate(skill)]
    entry=dict(pictureMarks=skill[2:])
    Receipts.complete_pictures(entry,dict(items=skill),4)
    assert len(entry['pictureMarks'])==2
    Receipts.complete_pictures(entry,dict(items=prior),4)
    assert len(entry['pictureMarks'])==4
    r.clue=2402
    r.phase_base=prior
    fresh=[dict(t,x=t['x']+5) for t in skill[:2]]
    assert r.reveal_info(prior+fresh)['reveal']['items']==fresh
    r.book=Receipts()
    r.book.entries['buy',2,7003]=dict(id=7003)
    r.room=True
    r.phase="buy"
    r.lastRound=2
    r.clue=7003
    r.audit=dict(round=2,outline_pending=7003)
    r.p=dict(q=[1,2,3,4])
    r.box=dict(q=[2,3,4,5])
    feed=Feedback()
    view=dict(mode="read",q=r.box['q'])
    feed.observe(r,view,str)
    assert view["clueUpdate"]["status"]=="待核格盘"
    del r.audit["outline_pending"]
    feed.observe(r,view,str)
    assert view["clueUpdate"]["status"]=="未读到对应轮廓"


def test_largest_title_single_character_wrap():
    from recognition.cards import wrapped_largest_title, observe
    from game_rules import CARDS
    import numpy as np

    def parse(top, low, key=None, read=None):
        return wrapped_largest_title(None, 2, key, top, low, read)

    head = "随机显示1件占格最多藏品的轮廉、品质和品"
    assert parse((head, .92), ("类。", .91)) == 15007
    assert parse((head, .92), ("。", .44)) == 15007
    assert parse((head, .72), ("", 0)) is None
    assert parse((head, .92), ("其他信息", .95)) is None
    short = ("随机显示1件占格最多藏品的品质和品", .96)
    assert parse(short, ("类。", .91), 15008) == 15008
    conflict = ("随机显示1件占格最多健品的驼率，品质和品", .85)
    def retry(im, boxes):
        assert boxes == [(599, 301, 809, 322)]
        return [(head, .89)]
    assert parse(conflict, ("", 0), 15008, retry) == 15007
    assert parse(conflict, ("", 0), 15008, lambda *_: [conflict]) is None
    for k, card in CARDS.items():
        if k != 15007:
            assert parse((card["label"], .99), ("", 0)) is None
    for slot in range(3):
        tops = [("随机显示1件占格最多藏品的轮廓。", .99),
                ("随机显示5件藏品的品质。", .99)]
        tops.insert(slot, (head, .92))
        def read(im, boxes):
            return [tops[(y - 109) // 96] if x == 598 and y in (109, 205, 301)
                    else ("。", .44) if x == 598 else ("6,000", .99)
                    for x, y, _, _ in boxes]
        audit = {}
        menu = observe(np.zeros((480, 852, 3), np.uint8), "buy", 5, read,
                       lambda im, i: False, {}, audit)
        expected = [15001, 2105]
        expected.insert(slot, 15007)
        assert [c["id"] for c in menu.offers] == expected
        assert all(c["price"] == 6000 for c in menu.offers)
        assert audit["wrapped_largest_slot"] == slot + 1


if __name__ == "__main__":
    test_largest_title_single_character_wrap()
    test_receipt_attribution()
    test_wrapped_acquired()
    test_live_menu()
    test_leader()
    test_category_review()
    print("clue review ok")
