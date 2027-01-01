"""Recovery retains price evidence, closed grades, geometry and cancellation."""

from unittest.mock import patch

import numpy as np
from game_rules import ITEMS, WEALTHY
from valuation.bank import Bank
from valuation.layout_check import packed
from valuation.ordered import SearchExhausted
from valuation.service import Evidence, supported
from valuation.work import Cancelled, obsolete


ROOM = WEALTHY.name
C, B, A, S = [
    next(j for j, (g, c, w, h, p) in enumerate(ITEMS) if g == q and w == h == 1)
    for q in "CBAS"
]


def recovery():
    bank = Bank(room=ROOM)
    tiles = [dict(x=0, y=0, w=1, h=1, q="C"), dict(x=1, y=0, w=1, h=1, q="B")]
    e = Evidence.capture("CB", tiles, {8202: 1}, (0, 0.0))
    assert e.confirmed
    ids = np.tile(np.array([C, B, A, S], np.uint16), (120, 1))
    result = dict(
        source=Bank(ids, room=ROOM),
        at=np.tile(np.arange(4), (120, 1)),
        w=np.ones(120) / 120,
        layouts=10,
        ess=120,
        ordered=True,
    )
    for error in (SearchExhausted("limit"), dict(ess=3), None):
        with patch("valuation.service.compute", side_effect=[error, result]) as solve:
            obs = Evidence.capture("CB", tiles, {}, (0, 0.0))
            p = obs.estimate(bank, (), None)
            assert p["layoutRecovery"] and supported(p) and obs.confirmed
            assert [call.kwargs["confirmed"] for call in solve.call_args_list] == [
                True,
                False,
            ]
    with patch(
        "valuation.service.compute", side_effect=[SearchExhausted("limit"), result]
    ) as solve:
        assert e.estimate(bank, (), None)["layoutRecovery"] == "limit"
        a, b = solve.call_args_list
        assert a.args[1:4] == b.args[1:4] and a.kwargs["seed"] == b.kwargs["seed"]
    for failure in (ValueError("clue conflict"), Cancelled()):
        with patch("valuation.service.compute", side_effect=failure) as solve:
            try:
                e.estimate(bank, (), None)
            except type(failure):
                pass
            else:
                raise AssertionError("swallowed error")
            assert solve.call_count == 1
    with patch(
        "valuation.service.compute",
        side_effect=[SearchExhausted("limit"), dict(result, at=result["at"] + 1)],
    ):
        try:
            e.estimate(bank, (), None)
        except SearchExhausted:
            pass
        else:
            raise AssertionError("invalid recovery geometry")
    token = obsolete.set(lambda: True)
    try:
        with patch(
            "valuation.service.compute", side_effect=SearchExhausted("limit")
        ) as solve:
            try:
                e.estimate(bank, (), None)
            except Cancelled:
                pass
            else:
                raise AssertionError("recovery after cancellation")
            assert solve.call_count == 1
    finally:
        obsolete.reset(token)


def empty_partition():
    from valuation.neutral import partition

    # Two six-cell price pivots cover 12 of the remaining 15 A cells.
    # No random choices remain. Only the exactly satisfied case is legal.
    assert partition([], {}, {2: 3}, [0] * 5, [], 0.7, None) == 0
    assert partition([], {}, {2: 0}, [0] * 5, [], 0.7, None) == 0.7
    assert partition([], {}, {}, [0] * 5, [], 0.7, None) == 0.7


def geometry():
    # Both 64-bit words, zero-weight invalid rows, padding, and overflow.
    ids = np.full((3, 98), C, dtype=np.uint16)
    ids[:, -1] = len(ITEMS)
    at = np.tile(np.arange(98, dtype=np.int16), (3, 1))
    at[:, -1] = -1
    p = dict(source=Bank(ids, room=ROOM), at=at, w=np.array([0.4, 0.6, 0.0]))
    at[2, :] = 0
    assert packed(p)
    for bad in (0, 96, 97, 120, -1):
        at[0, 64] = bad
        assert not packed(p)
    at[0, 64] = 64
    assert packed(p)
    p["w"] = np.zeros(3)
    assert not packed(p)


def stream():
    from types import SimpleNamespace
    import box_stream

    bank = Bank(room=ROOM)
    e = Evidence.capture("CB", [dict(x=0, y=0, w=1, h=1, q="C")], {}, (0, 0.0))
    ids = np.tile(np.array([C, A, S], np.uint16), (120, 1))
    p = dict(
        source=Bank(ids, room=ROOM),
        at=np.tile(np.arange(3), (120, 1)),
        w=np.ones(120) / 120,
        layouts=10,
        ess=120,
        ordered=True,
    )
    job = (19, e, bank, (), None, "first")
    with patch.object(box_stream, "epoch", SimpleNamespace(value=19), create=True):
        with patch(
            "valuation.service.compute", side_effect=[SearchExhausted("limit"), p]
        ) as solve:
            recovered = box_stream.sample(job, 38121, 224)
            assert recovered["layoutRecovery"] == "limit"
            assert [x.kwargs["n"] for x in solve.call_args_list] == [224, 224]
            assert [x.kwargs["seed"] for x in solve.call_args_list] == [38121, 38121]
        with patch("valuation.service.compute", return_value=p) as solve:
            assert box_stream.sample(job, 38121, 224) is p
            assert solve.call_count == 1 and "layoutRecovery" not in p
        with patch.object(Evidence, "estimate", side_effect=SearchExhausted("miss")):
            assert box_stream.sample(job, 259831, 224) is None
            assert box_stream.sample(job, 259831, 896) is None
        from valuation.ordered import PartitionLimit
        with patch.object(Evidence, "estimate", side_effect=PartitionLimit("split")):
            assert box_stream.sample(job, 259831, 224) == {"pendingGrid":"split"}
            assert box_stream.sample(job, 259831, 896) == {"pendingGrid":"split"}
        with patch.object(Evidence, "estimate", side_effect=ValueError("contradiction")):
            assert box_stream.sample(job, 259831, 224) == {"invalid":"contradiction"}
            assert box_stream.sample(job, 259831, 896) == {"invalid":"contradiction"}
    assert not hasattr(bank, "stream_retry")
    with patch("valuation.service.compute", return_value=None) as solve:
        assert e.estimate(bank, (), None, recover=False) is None
        assert solve.call_count == 1


def ungraded_area():
    # 96 cells have outlines, but 16 of those have no grade yet. S needs
    # 30 more cells beyond its known 17, despite only 24 empty cells.
    outlines = [
        (0, 0, 2, 3, "A"),
        (2, 0, 2, 2, "A"),
        (4, 0, 1, 2, "战术装备"),
        (5, 0, 1, 2, "A"),
        (6, 0, 3, 2, "A"),
        (9, 0, 1, 1, "C"),
        (10, 0, 2, 1, "B"),
        (9, 1, 3, 3, "B"),
        (2, 2, 3, 3, "A"),
        (0, 3, 1, 2, "B"),
        (1, 3, 1, 1, "B"),
        (1, 4, 1, 2, "C"),
        (9, 4, 3, 3, "S"),
        (2, 5, 1, 2, "B"),
        (3, 5, 1, 1, "A"),
        (4, 5, 2, 1, "A"),
        (6, 5, 3, 4, "收藏纪念"),
        (0, 6, 1, 2, "珠宝饰品"),
        (3, 6, 1, 1, "C"),
        (4, 6, 2, 3, "S"),
        (1, 7, 2, 2, "A"),
        (9, 7, 3, 2, "A"),
        (0, 8, 1, 2, "S"),
        (3, 8, 1, 1, "A"),
        (1, 9, 1, 1, "Z"),
        (2, 9, 1, 1, "C"),
    ]
    tiles = [
        {"x": x, "y": y, "w": w, "h": h, "q" if len(label) == 1 else "c": label}
        for x, y, w, h, label in outlines
    ]
    facts = {8001: "Z", 8206: 2, 8102: 16, 8104: 47}
    bank = Bank(room=ROOM)
    post = Evidence.capture("CBA", tiles, facts, (0, 0.0)).estimate(bank, [], None)
    assert supported(post) and packed(post)
    keep = post["w"] > 0
    src = post["source"]
    assert (src.qa[3, keep] == 47).all() and (src.n[4, keep] == 2).all()
    assert (src.qa[1, keep] == 16).all()
    # Unknown grades cannot make the 63 cells assigned to other grades
    # available to S. A genuine contradiction must still be rejected.
    try:
        Evidence.capture("CBA", tiles, {**facts, 8104: 58}, (0, 0.0)).estimate(
            bank, [], None
        )
    except ValueError as exc:
        assert "占格" in str(exc)
    else:
        raise AssertionError("Impossible grade area was accepted")


def test_exhaustion_does_not_spin():
    from reader import Reader
    reader = Reader()
    reader.phase = "buy"
    reader.lastRound = 2
    reader.hero = 2
    reader.skill.closed = "CB"
    reader.current = reader.skill.confirmed = [
        dict(q="C",x=0,y=0,w=1,h=1), dict(q="B",x=1,y=0,w=1,h=1)
    ]
    with patch.object(Evidence, "estimate", side_effect=SearchExhausted("limit")) as estimate:
        for _ in range(15):
            reader.issue = None
            reader.update(None)
        assert estimate.call_count == 1
        reader.issue = None
        reader.facts = {8001:"S"}
        reader.update(None)
        assert estimate.call_count == 2


def test_sparse_marker():
    # A partial point inside a wide unobserved prefix. Preserve all thirteen
    # pre-purchase observations, without reading later clues or the outcome.
    from dataclasses import replace
    from valuation.ordered import exceeds_limit

    tiles = [
        {'x': 11, 'y': 0, 'q': 'C', 'w': 1, 'h': 2},
        {'x': 7, 'y': 5, 'q': 'C', 'w': 1, 'h': 2},
        {'x': 2, 'y': 6, 'q': 'C', 'w': 1, 'h': 1},
        {'x': 2, 'y': 7, 'q': 'C', 'w': 1, 'h': 2},
        {'x': 6, 'y': 7, 'q': 'C', 'w': 1, 'h': 2},
        {'x': 0, 'y': 8, 'q': 'C', 'w': 1, 'h': 2},
        {'x': 3, 'y': 8, 'q': 'C', 'w': 1, 'h': 1},
        {'x': 9, 'y': 2, 'q': 'S'},
        {'x': 1, 'y': 6, 'q': 'A', 'w': 1, 'h': 2, 'c': '工业物资'},
        {'x': 7, 'y': 7, 'q': 'S', 'w': 1, 'h': 2, 'c': '日用服饰'},
        {'x': 8, 'y': 0, 'q': 'Z', 'w': 3, 'h': 2, 'c': '战术装备'},
        {'x': 1, 'y': 8, 'q': 'B', 'w': 1, 'h': 1},
        {'x': 4, 'y': 8, 'q': 'B', 'w': 1, 'h': 1},
    ]
    e = Evidence.capture("CB", tiles, {}, (0,0.), confirmed=True)
    bank = Bank(room=ROOM)
    exceeds_limit.cache_clear()
    result = e.estimate(bank, [], None, 224, recover=False)
    assert supported(result) and packed(result) and result["layoutRecovery"]
    reference = replace(e,confirmed=False).estimate(bank, [], None, 224, recover=False)
    np.testing.assert_array_equal(result["v"],reference["v"])
    np.testing.assert_array_equal(result["w"],reference["w"])
    again = e.estimate(bank, [], None, 224, recover=False,seed=2121)
    assert supported(again) and packed(again)
    assert exceeds_limit.cache_info().hits >= 1


def test_exact_count_markers():
    # Only evidence visible before bidding. No settlement or outcome.
    from game_rules import CATS, GRADES
    marks = [dict(x=x,y=y,c=c) for x,y,c in [
        (5,0,"珠宝饰品"),(8,0,"音像文件"),(5,3,"珠宝饰品"),(4,7,"珠宝饰品")]]
    e = Evidence.capture("",marks,{8509:79071.43,8206:3,8201:29},(0,0.),confirmed=False)
    bank = Bank(room=ROOM)
    post = e.estimate(bank,[],None,224,recover=False)
    assert supported(post) and packed(post)
    active = post["w"]>0
    src = post["source"]
    assert ((src.v[active]>0).sum(1)==29).all()
    assert ((src.q[active]==GRADES.index("Z")+1).sum(1)==3).all()
    mask = src.c[active]==CATS.index("战术装备")+1
    assert np.allclose((src.v[active]*mask).sum(1)/mask.sum(1),79071.43,atol=.005,rtol=0)
    with patch("valuation.service.compute",side_effect=[SearchExhausted("miss"),post]) as solver:
        assert supported(e.estimate(bank,[],None))
        assert [c.kwargs["n"] for c in solver.call_args_list]==[224,896]



def test_full_grade_markers():
    # The fourth-round skill supplied all visible dots. Neither the
    # settlement nor the complete item identities enter this regression.
    from game_rules import CATS, GRADES

    marks = [
        {'x': 4, 'y': 0, 'q': 'S', 'c': '收藏纪念'},
        {'x': 10, 'y': 0, 'q': 'A', 'c': '战术装备'},
        {'x': 8, 'y': 2, 'q': 'A', 'c': '收藏纪念'},
        {'x': 8, 'y': 4, 'q': 'S', 'c': '日用服饰'},
        {'x': 11, 'y': 4, 'q': 'S', 'c': '日用服饰'},
        {'x': 0, 'y': 2, 'q': 'B'},
        {'x': 2, 'y': 6, 'q': 'S'},
        {'x': 8, 'y': 7, 'q': 'S'},
        {'x': 1, 'y': 0, 'q': 'B'},
        {'x': 7, 'y': 0, 'q': 'A'},
        {'x': 11, 'y': 0, 'q': 'C'},
        {'x': 0, 'y': 1, 'q': 'A'},
        {'x': 7, 'y': 2, 'q': 'A'},
        {'x': 10, 'y': 2, 'q': 'S'},
        {'x': 11, 'y': 2, 'q': 'S', 'c': '日用服饰'},
        {'x': 0, 'y': 3, 'q': 'A'},
        {'x': 2, 'y': 3, 'q': 'A'},
        {'x': 3, 'y': 3, 'q': 'B'},
        {'x': 10, 'y': 3, 'q': 'C'},
        {'x': 4, 'y': 4, 'q': 'A'},
        {'x': 5, 'y': 4, 'q': 'A'},
        {'x': 2, 'y': 5, 'q': 'A'},
        {'x': 3, 'y': 5, 'q': 'A'},
        {'x': 0, 'y': 6, 'q': 'A'},
        {'x': 5, 'y': 6, 'q': 'C'},
        {'x': 11, 'y': 6, 'q': 'A', 'c': '日用服饰'},
        {'x': 10, 'y': 7, 'q': 'S'},
        {'x': 5, 'y': 8, 'q': 'S'},
        {'x': 7, 'y': 8, 'q': 'A', 'c': '日用服饰'},
        {'x': 0, 'y': 9, 'q': 'B'},
        {'x': 2, 'y': 9, 'q': 'A'},
        {'x': 3, 'y': 9, 'q': 'A'},
        {'x': 0, 'y': 0, 'q': 'A', 'c': '珠宝饰品'},
    ]
    facts = {8201:33,8202:3,8102:14,8518:631666.67,8401:145000}
    bank = Bank(room=ROOM)
    e = Evidence.capture("", marks, facts, (0,0.), confirmed=False)
    for seed in (3000001,3007920):
        post = e.estimate(bank, [], None, 896, seed=seed, recover=False)
        assert supported(post) and packed(post)
        live = post["w"] > 0
        src = post["source"]
        assert np.all((src.v[live]>0).sum(1) == 33)
        for key, value in facts.items():
            if key == 8401:
                assert ((src.v[live]==145000) & (src.q[live]==4)).any(1).all()
            else:
                assert np.allclose(src.signal(key)[live], value, atol=.005, rtol=0)
        # Every marker is the unique origin of an item with matching labels.
        wh = np.array([t[2:4] for t in ITEMS])[src.ids[live]]
        at = post["at"][live].astype(int)
        for mark in marks:
            dx,dy = mark["x"] - at%12, mark["y"] - at//12
            hit = (dx>=0)&(dy>=0)&(dx<wh[:,:,0])&(dy<wh[:,:,1])
            assert (hit.sum(1)==1).all()
            assert (at[hit] == mark["x"] + 12*mark["y"]).all()
            assert (src.q[live][hit] == GRADES.index(mark["q"])+1).all()
            if mark.get("c"):
                assert (src.c[live][hit] == CATS.index(mark["c"])+1).all()

    del facts[8201]
    with patch("valuation.spatial._marked_paths",side_effect=AssertionError("unverified dots")):
        Evidence.capture("",marks,facts,(0,0.),confirmed=False).estimate(
            bank,[],None,224,recover=False)


if __name__ == "__main__":
    test_full_grade_markers()
    test_exact_count_markers()
    test_sparse_marker()
    test_exhaustion_does_not_spin()
    ungraded_area()
    recovery()
    empty_partition()
    geometry()
    stream()
    print("Confirmed layout recovery and empty grade partition OK")
