from types import SimpleNamespace

from clue_preview import Preview, eligible, grouped, hint, price
from decision.venue_market import WealthyMarket
from game_rules import WEALTHY
from valuation.bank import Bank
from valuation.service import Evidence

ROWS = [(2402, 6000, False), (8205, 6000, False), (14002, 6000, False)]


def test_hint_is_display_only():
    for caps, slot in [([50000, 300, 1], 1), ([30000, 29000, 0], None), ([0]*3, None)]:
        view = dict(mode="read", title="核对", quickQuote=dict(caps=caps))
        original = view.copy()
        hint(view, ROWS, "buy")
        assert view.pop("earlyClue")["slot"] == slot
        assert view == original


def test_no_hint_on_unsafe_or_decided_menu():
    for field in ("lotPending", "repeatBox", "secondPurchase", "subsetNote", "slot",
                  "transition", "informationOnly", "reveal", "freeScenarios"):
        view = dict(mode="wait", refining=True)
        view[field] = 1
        hint(view, ROWS, "buy", [100000, 0, 0])
        assert "earlyClue" not in view
    for view in [dict(mode="go"), dict(mode="pass"), dict(mode="read", menuSeconds=0)]:
        hint(view, ROWS, "buy", [100000, 0, 0])
        assert "earlyClue" not in view
    for rows in (ROWS[:2], ROWS[:2]+ROWS[:1], ROWS[:2]+[(14002, 6000, True)]):
        view = dict(mode="wait", refining=True)
        hint(view, rows, "buy", [100000, 0, 0])
        assert "earlyClue" not in view


def test_preview_does_not_follow_or_reuse_an_old_menu():
    reader = SimpleNamespace(key=("grid",), phase="lot", lastRound=4, reach=(1,), spent=20000)
    worker = Preview()
    worker.key = (reader.key, tuple(k for k, _, _ in ROWS), "lot", 4, (1,), 20000)
    worker.result = worker.key, [100000, 0, 0]
    view = dict(mode="wait", partialPrices=True)
    hint(view, ROWS, "lot", worker.current(reader, ROWS), owner_unknown=True)
    assert "勿加价" in view["earlyClue"]["label"]
    assert view["earlyClue"]["slot"] is None
    assert worker.current(reader, ROWS[::-1]) is None
    reader.key = ("changed",)
    assert worker.current(reader, ROWS) is None


def test_overlapping_means_and_random_highest_price():
    tiles = [dict(x=x, y=y, c=c, **({"q": q} if q else {})) for x, y, q, c in [
        (7, 0, "Z", "音像文件"), (6, 2, "Z", "珠宝饰品"), (9, 5, "A", "日用服饰"),
        (5, 6, "Z", "日用服饰"), (7, 7, "A", "收藏纪念"), (11, 8, "S", "收藏纪念"),
        (1, 5, "", "日用服饰"), (2, 4, "", "日用服饰"), (6, 9, "", "工业物资"),
        (2, 0, "", "音像文件"), (4, 0, "", "战术装备")]]
    facts = {8206: 4, 8518: 237500, 8509: 35888.89, 8513: 532500, 8205: 4, 8401: 1150000}
    evidence = Evidence.capture("", tiles, facts, (0, 0))
    assert eligible(evidence)
    bank = Bank(room=WEALTHY.name)
    local, post = grouped(bank, evidence, (), WealthyMarket([]))
    assert local.layout is not bank.layout and not hasattr(bank.layout, "preview_rank")
    assert post["layouts"] >= 12
    assert None not in price(local, post, [2001, 7006, 2202], "lot", 4, (1, .5, .75), 20000)


def test_worker_reprices_without_reusing_old_evidence(monkeypatch):
    import clue_preview
    evidence = Evidence.capture("", [{"x": 0, "y": 0, "q": "Z"}],
                                {8518: 237500, 8509: 35888.89}, (0, 0))
    reader = SimpleNamespace(key=evidence.key, phase="buy", lastRound=3, reach=(1,),
                             venue=WEALTHY.name, spent=14000, bank=None, room_values=(),
                             opponents=None, grid_disputed=False)
    monkeypatch.setattr(clue_preview, "grouped", lambda *args: (None, {}))
    monkeypatch.setattr(clue_preview, "price", lambda *args: [10000, 0, 0])
    worker = Preview()
    worker.update(reader, evidence, ROWS)
    worker.thread.join()
    for fee, phrase in [(6000, "+4,000"), (12000, "未超买价")]:
        rows = [(k, fee, g) for k, _, g in ROWS]
        view = dict(mode="wait", refining=True)
        hint(view, rows, "buy", worker.current(reader, rows))
        assert phrase in view["earlyClue"]["label"]
        assert view["earlyClue"]["slot"] is None
    reader.spent += 6000
    assert worker.current(reader, ROWS) is None


def test_lot_public_fade_and_missing_title():
    import numpy as np
    from recognition import cards

    image = np.zeros((480, 852, 3), np.uint8)
    title = cards.CARD_TITLES
    calls = []
    def read(_, boxes):
        calls.append(boxes)
        return [(title[2101], .97), ("", 0), ("", 0)]
    audit = {}
    assert cards.observe(image, "lot", 5, read, lambda *_: False, {}, audit,
                         public_ids={2101}) is None
    assert audit["public_fade"] and len(calls) == 1

    def live(_, boxes):
        if len(boxes) == 3:
            return [(title[2101], .97), ("", 0), (title[2201], .99)]
        if len(boxes) == 4:
            return [(title[8203], .96), ("", 0)]*2
        return [("3,000", .99)]*len(boxes)
    audit = {}
    menu = cards.observe(image, "lot", 5, live, lambda *_: False, {}, audit,
                         public_ids={2101})
    assert [row[0] for row in menu.rows] == [2101, 8203, 2201]
    assert audit["lot_title_retry"] == 2


def test_confirm_strong_lead_but_keep_ambiguous_and_changed_evidence_waiting():
    from decision.menu import MenuAdvice

    def run(values, phase="buy", seconds=20):
        cards = [dict(name=str(i), slot=i, fee=6000, gain=0, batchCaps=batch)
                 for i,batch in enumerate(values,1)]
        return MenuAdvice().apply(dict(phase=phase, round=1, cards=cards,
                                       menuSeconds=seconds), "grid", 1)
    lead = [[52000, 45000, 48000], [3000, 6000, 9000]]
    assert run(lead)["slot"] == 1
    assert "slot" not in run(lead, seconds=0)
    assert "slot" not in run([[15000, 9000, 15000], [1000]*3])
    assert "slot" not in run([[50000, 44000, 51000], [48000, 45000, 49000]])
    assert run([[44000, 52000]*4, [0, 1000]*4])["slot"] == 1


def test_hidden_means_preview_only():
    ev = Evidence.capture("", [], {8515: 3000, 8516: 12000}, (0, 0))
    assert eligible(ev)
    assert not eligible(Evidence.capture("", [], {8515: 3000}, (0, 0)))
    assert not eligible(Evidence.capture("", [{"x": 0, "y": 1, "topCell": 0}],
                                         {8515: 3000, 8516: 12000}, (0, 0)))


def test_dense_preview_keeps_constraints_and_independent_inventories():
    import numpy as np
    from clue_preview import inventory_support
    from valuation.constraints import Plan

    facts = {8509: 200000, 8519: 900166.67, 8503: 380625, 8516: 11650,
             8513: 980000, 8512: 680750, 8510: 5160, 8511: 43780,
             8518: 102060, 8504: 1500000, 8502: 25166.67}
    evidence = Evidence.capture("", [], facts, (0, 0))
    bank = Bank(room=WEALTHY.name)
    local, post = grouped(bank, evidence, (), WealthyMarket([]))
    assert inventory_support(post) >= 24
    valid = Plan(facts).likelihood(post["source"], final=True)
    assert np.all(valid[post["w"] > 0] > 0)
    assert None not in price(local, post, [2402, 8205, 14002], "lot", 4, (1,.5,.75), 18000)
    same = SimpleNamespace(ids=np.array([[1,2], [2,1], [1,2]]))
    assert inventory_support(dict(source=same, w=np.array([.5,.3,.2]))) == 1


def test_opening_comparisons_and_short_consensus():
    from box_stream import opening_jobs
    from decision.menu import split_leader

    menu = (1, (2402, 8205, 14002), (1,.5,.75), 0, "buy")
    for workers in (6,7,8,12):
        jobs = opening_jobs(menu, WEALTHY.name, workers)
        assert len(jobs) <= workers and jobs.count(None) >= 2
        assert jobs.count(menu) == min(6, workers-2)
    assert opening_jobs(menu[:-1]+("lot",), WEALTHY.name, 12).count(None) == 3
    best = dict(slot=1, gain=30000, fee=6000, samples=4, batchCaps=[35000,37000]*2)
    other = dict(slot=2, gain=10000, fee=6000, samples=4, batchCaps=[16000]*4)
    assert split_leader([best, other], best)
    assert not split_leader([best, dict(other, gain=22000, batchCaps=[28000]*4)], best)
    assert not split_leader([best, dict(other, batchCaps=[38000,38000,0,0])], best)
