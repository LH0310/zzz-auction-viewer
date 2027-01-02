from game_rules import WEALTHY, PUBLIC
from valuation.offer_presence import observe, target


def test_offer_scope():
    assert all(target(k) == (2, 5) for k in [3005, 8105, 8206, 8305, 8504])
    assert all(target(k) == (3, 4) for k in [7004, 8308, 8512])
    assert all(target(k) is None for k in [8515, 8518, 8519, 14001, 8001, 2001])
    a = dict(offers=[dict(id=k, price=6000) for k in [3005, 8001, 8518]])
    seen = observe(frozenset(), a, "buy", WEALTHY.name)
    assert seen == {(2, 5)}
    assert observe(seen, a, "lot", PUBLIC.name) == frozenset()
    a["offers"][0]["id"] = 7004
    assert observe(seen, a, "lot", WEALTHY.name) == {(2, 5), (3, 4)}
    assert observe(seen, a, "pub", WEALTHY.name) == seen
    assert observe(seen, dict(a, unstable=True), "buy", WEALTHY.name) == seen
    a["offers"][0]["given"] = True
    assert observe(seen, a, "lot", WEALTHY.name) == seen


def test_menu_only_ignores_redundant_card_without_changing_price(monkeypatch):
    from reader import Reader
    from valuation.scene_live import capture
    from selection_evidence import Reveal
    from decision.menu import choose, MenuAdvice, information_hint

    monkeypatch.delenv("AUCTION_OFFER_PRESENCE", raising=False)
    reader = Reader()
    reader.room, reader.rules, reader.venue = True, WEALTHY, WEALTHY.name
    reader.phase, reader.lastRound = "lot", 1
    reader.audit = dict(offers=[dict(id=k,price=2000,given=False)
                                for k in (3005,8102,8001)])
    before = capture(reader, "", [], (0,0.), False, Reveal())
    reader.observe_menu_targets("lot")
    after = capture(reader, "", [], (0,0.), False, Reveal())
    assert before == after and before.key == after.key
    assert reader.skip_highest_card() and not hasattr(reader, "offer_targets") and not reader.facts
    for phase in ("lot","buy"):
        rows = [(k,6000,False) for k in (8201,8001,8401)]
        menu = (2, (8201,8001,8401), None, 0, phase)
        prices = {k:(v,"test",None,[v]*6) for k,v in zip(menu[1],(9000,50000,3000))}
        post = dict(_purchase=(menu,prices))
        info = dict(phase=phase,round=2,hist=dict(mean=6000000),q=[1,2,3,4],menuSeconds=2)
        original = choose(None,post,phase,2,rows,None,0,info)
        view = choose(None,post,phase,2,rows,None,0,info,skip_highest=reader.skip_highest_card())
        MenuAdvice().apply(view,(),1.)
        assert original["slot"] == 2 and view["slot"] == 1
        assert view["cards"][1]["budget"] == 0 and prices[8001][0] == 50000
        assert original["hist"] == view["hist"] and original["q"] == view["q"]
        assert information_hint(rows,6000,{},"",set(),skip_highest=True).get("slot") != 2
    reader.facts[8206] = 0
    assert not reader.skip_highest_card()
    reader.reset()
    assert not reader.menu_z_seen
