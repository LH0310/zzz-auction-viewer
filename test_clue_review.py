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


if __name__ == "__main__":
    test_wrapped_acquired()
    test_live_menu()
    test_leader()
    test_category_review()
    print("clue review ok")
