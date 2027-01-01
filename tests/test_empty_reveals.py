"""Empty grade, category and skill reveals across the playable roster."""

from unittest.mock import patch

import cv2 as cv
import numpy as np

from clue_feedback import missing_outline
from game_rules import CARDS, CATS, GRADES, ROLES, VENUES, WEALTHY
from decision.opponents import Ledger
from reader import Reader
from valuation.bank import Bank


C = [("C", 0, 0, 1, 1)]
B = [("B", 5, 2, 3, 3), ("B", 11, 2, 1, 2), ("B", 3, 3, 1, 1), ("B", 1, 7, 1, 1)]
A = [("A", 8, 0, 2, 3), ("A", 8, 3, 2, 3)]


def board(tiles=()):
    im = np.zeros((480, 852, 3), np.uint8)
    grid = im[105:405, 118:478]
    grid[:] = 22
    grid[::30] = grid[:, ::30] = 10
    for grade, x, y, w, h in tiles:
        hue = {"C": 70, "B": 108, "A": 138}[grade]
        colour = cv.cvtColor(np.uint8([[[hue, 180, 130]]]), cv.COLOR_HSV2BGR)[0, 0]
        grid[30*y+2:30*(y+h)-2, 30*x+2:30*(x+w)-2] = colour
    return im


def reader(rules=WEALTHY):
    with patch("reader.RapidOCR"):
        r = Reader()
    r.started = r.room = True
    r.venue = rules.name
    r.rules = rules
    r.bank = Bank(room=rules.name)
    r.spent = 0
    return r


def scan(r, im, rd, now, phase="buy"):
    r.phase = phase
    r.lastRound = rd
    r.audit = dict(round=rd, spent=0)
    r._prepare_grid(im, rd, 2, None, now)


def settle(r, im, rd, start=0., phase="buy"):
    for i in range(9):
        scan(r, im, rd, start + i * .25, phase)


def test_empty_opening_then_public_clue_and_early_final():
    r = reader()
    r.opponents = Ledger(r.rules).before("")
    im = board()
    for now in (0., .05, .1, .15):
        scan(r, im, 1, now)
        assert r.issue and not r.skill.closed
    settle(r, im, 1, .2)
    assert not r.issue and r.skill.closed == "C" and not r.current
    info = r.update(im)
    assert info["q"] and info["skill"] == "C 0件/0格"
    assert not r.facts and not r.received
    rows = [(k, r.rules.buy_price, False) for k in (8202, 8205, 2601)]
    menu = r.choose("buy", 1, rows, dict(info, round=1))
    assert menu["mode"] in ("go", "pass") and menu["cards"][0]["budget"] == 0

    settle(r, board(A), 1, 3., "pub")
    assert not r.issue and len(r.current) == 2
    im = board(B + A)
    settle(r, im, 2, 6.)
    assert not r.issue and r.skill.closed == "CB" and len(r.current) == 6
    scan(r, im, 2, 9., "bid")
    info = r.update(im)
    assert info["q"] and "B 4件/13格" in info["skill"]
    assert r.final_view(dict(info, round=2)).get("cap") is not None


def test_attach_in_round_two_without_c_in_each_venue():
    im = board(B + A)
    for rules in VENUES.values():
        r = reader(rules)
        settle(r, im, 2, phase="bid")
        assert not r.issue and r.skill.closed == "CB"
        info = r.update(im)
        assert not r.issue and info["q"] and info["visible"] == 6
        assert info["skill"] == "C 0件/0格 · B 4件/13格"
        assert not r.facts
        assert not r.p["source"].n[0][r.p["w"] > 0].any()


def test_empty_later_grades_and_late_recovery():
    r = reader()
    settle(r, board(C), 1)
    settle(r, board(C), 2, 3.)
    assert not r.issue and r.skill.closed == "CB" and len(r.current) == 1
    # A real B appearing after the empty vote must still pass the normal
    # two-read confirmation. No synthetic receipt should prevent it.
    im = board(C + B)
    scan(r, im, 2, 5.5)
    assert r.issue and len(r.skill.confirmed) == 1
    scan(r, im, 2, 5.75)
    assert not r.issue and len(r.current) == 5
    settle(r, im, 3, 6.)
    assert not r.issue and r.skill.closed == "CBA" and not r.facts
    assert "A 0件/0格" in r.update(im)["skill"]
    settle(r, board(B), 3, 9.)
    assert r.issue and len(r.skill.confirmed) == 5


def test_blank_or_interrupted_reads_cannot_certify_zero():
    r = reader()
    im = board()
    for fill in (0, 22):
        settle(r, np.full_like(im, fill), 1)
        assert r.issue and not r.skill.closed
    partial = im.copy()
    partial[135:165, 148:178] = 0
    settle(r, partial, 1)
    assert r.issue and not r.skill.closed
    sticker = im.copy()
    sticker[180:220, 118:148] = 255
    settle(r, sticker, 1)
    assert r.board_state.stickers.covered and r.issue and not r.skill.closed
    for now in (3., 3.3, 3.6):
        scan(r, im, 1, now)
    with patch("reader.picker_open", return_value=True):
        scan(r, im, 1, 3.9)
    scan(r, im, 1, 4.2)
    assert r.issue and not r.skill.closed
    r.refresh_grid()
    scan(r, im, 1, 5.)
    assert r.issue and not r.skill.closed
    settle(r, board(C), 1, 6.)
    assert not r.issue and len(r.current) == 1


def test_no_votes_across_ambiguous_frames_roles_or_matches():
    r = reader()
    im = board()
    for now in (0., .3, .6):
        scan(r, im, 1, now)
    ambiguous = im.copy()
    ambiguous[109:131, 122:128] = (30, 135, 30)
    scan(r, ambiguous, 1, .9)
    assert r.audit.get("colour_gaps")
    scan(r, im, 1, 1.1)
    assert r.issue and not r.skill.closed
    settle(r, im, 1, 1.2)
    assert r.skill.closed == "C"
    r.options("general", "auto")
    settle(r, im, 1, 4.)
    assert not r.skill.closed and not r.issue and not r.facts
    r.options("miyabi", "auto")
    scan(r, im, 1, 7.)
    assert r.issue and not r.skill.closed
    settle(r, im, 1, 7.1)
    r.reset()
    assert not r.skill.closed and not r.facts


def test_positive_clues_and_markers_prevent_empty_reveal():
    r = reader()
    im = board()
    for facts in ({8202: 1}, {8301: 1500}, {8001: "C"}):
        r.facts = facts
        settle(r, im, 1)
        assert r.issue and not r.skill.closed
    r.facts = {}
    with patch.object(r, "read_board", return_value=[dict(x=3, y=3, q="C")]):
        settle(r, im, 1)
    assert r.issue and not r.skill.closed
    r.facts = {8202: 0}
    scan(r, im, 1, 3.)
    assert not r.issue and r.skill.closed == "C"


def test_independent_zero_clues_and_multiple_empty_grades():
    r = reader()
    im = board()
    r.facts = {8301: 0, 8102: 0, 8502: 0}
    scan(r, im, 3, 0., "bid")
    assert not r.issue and r.skill.closed == "CBA" and not r.current
    assert set(r.facts) == {8301, 8102, 8502}

    r = reader()
    r.facts = {8102: 2}
    settle(r, im, 2)
    assert r.issue and not r.skill.closed
    r.facts = {}
    settle(r, im, 2, 3.)
    assert not r.issue and r.skill.closed == "CB"
    assert r.update(im)["skill"] == "C 0件/0格 · B 0件/0格"
    r.facts = {8502: 7000}
    settle(r, im, 3, 6.)
    assert r.issue and r.skill.closed == "CB"


def public_view(r, hero, rd, key, im, start):
    r.phase, r.lastRound = "pub", rd
    for i in range(3):
        offers = [dict(id=key, given=True, price=None)]
        r.offer_values(rd, offers)
        r.audit = dict(round=rd, offers=offers)
        r._prepare_grid(im, rd, hero, None, start + i * .25)
    view = r.explain(dict(r.update(im), mode="read", round=rd))
    r.feedback.observe(r, view, str)
    return view


def test_other_roles_keep_pricing_without_revealed_targets():
    empty, populated = board(), board(B)
    for hero in ROLES:
        if hero == 2:
            continue  # The progressive skill has its own timing checks above.
        r = reader()
        if hero == 5:
            r.disclosures.listed.add(CATS[0])
        for rd, key, im in [(1, 3005, empty), (2, 7001, populated)]:
            view = public_view(r, hero, rd, key, im, rd * 3.)
            assert r.hero == hero and not r.issue and not r.skill.closed
            assert view["q"] and not r.facts
            assert view["reason"] == "未读到对应轮廓 · 按已有线索估值"
            assert not view["clueUpdate"]["applied"]
            assert not r.complete.pending and not r.complete.proved
        r.phase = "bid"
        r.audit = dict(round=2)
        r._prepare_grid(populated, 2, None, None, 9.)
        info = r.update(populated)
        assert not r.issue and r.final_view(dict(info, round=2)).get("cap") is not None


def test_late_public_outline_replaces_empty_feedback():
    r = reader()
    first = public_view(r, 5, 1, 3001, board(), 0.)
    assert first["clueUpdate"]["status"] == "未读到对应轮廓"
    assert not r.facts
    second = public_view(r, 5, 1, 3001, board(C), 1.)
    assert second["clueUpdate"]["applied"] and second["clueUpdate"]["detail"] == "1 件"
    assert "格盘已读 1 件" in second["reason"]
    assert r.facts.get(8202) != 0


def test_empty_status_follows_the_displayed_estimate_and_respects_occlusion():
    r = reader()
    settle(r, board(), 1)
    public_view(r, 2, 1, 3001, board(), 3.)
    r.box = dict(q=[1, 2, 3, 4])
    view = dict(mode="read", q=r.box["q"], closed="C")
    r.feedback.observe(r, view, str)
    assert view["reason"] == "已知信息 · C 级 0 件"
    assert not r.facts
    r.audit["picker_open"] = True
    view = dict(mode="read", q=r.box["q"], closed="C", reason="遮挡")
    r.feedback.observe(r, view, str)
    assert view["reason"] == "遮挡"


def test_whole_group_feedback_distinguishes_unknown_from_zero():
    for i, grade in enumerate(GRADES):
        card = CARDS[3001 + i]
        assert missing_outline(card, [], {}, "")[0] == "未读到对应轮廓"
        assert missing_outline(card, [], {8202 + i: 0}, "") == ("已知信息", f"{grade} 级 0 件")
        assert missing_outline(card, [dict(q=grade)], {}, "") is None
    for key in range(7001, 7007):
        card = CARDS[key]
        number = card["args"][1]
        name = CATS[number - 1]
        assert missing_outline(card, [], {}, "")[0] == "未读到对应轮廓"
        assert missing_outline(card, [], {8508 + number: 0}, "") == ("已知信息", f"{name} 0 件")
        assert missing_outline(card, [dict(c=name)], {}, "") is None
    assert missing_outline(CARDS[3001], [], {}, "C") == ("已知信息", "C 级 0 件")
    assert missing_outline(CARDS[3005], [], {8001: "S"}, "") == ("已知信息", "Z 级 0 件")
    assert missing_outline(CARDS[3005], [], {8206: 1}, "")[0] == "未读到对应轮廓"


def dim_board(hue, value=57, saturation=180):
    im = board()
    colour = np.uint8([[[hue, saturation, value]]])
    im[107:133, 120:146] = cv.cvtColor(colour, cv.COLOR_HSV2BGR)[0, 0]
    return im


def test_faint_grade_cannot_certify_zero():
    for rd, hue in enumerate((70, 108, 138), 1):
        r = reader()
        im = dim_board(hue)
        settle(r, im, rd)
        assert r.issue and "CBA"[rd - 1] not in r.skill.closed
        assert not r.skill.empty_vote and not r.facts
        if rd == 1:
            assert not r.update(im).get("q")
            # At the normal threshold the actual footprint must still count.
            settle(r, dim_board(hue, 58), rd, 3.)
            assert r.skill.closed == "C" and len(r.current) == 1
            assert r.current[0]["q"] == "C"


def test_faint_grade_breaks_votes_but_respects_independent_zero():
    r = reader()
    for now in (0., .3, .6):
        scan(r, board(), 1, now)
    scan(r, dim_board(70, 40), 1, .9)
    assert not r.skill.empty_vote
    scan(r, board(), 1, 1.1)
    assert r.issue and not r.skill.closed
    settle(r, board(), 1, 1.4)
    assert r.skill.closed == "C" and not r.current

    r = reader()
    r.facts = {8301: 0}
    scan(r, dim_board(70), 1, 0.)
    assert r.skill.closed == "C" and not r.current
    assert r.facts == {8301: 0}


def test_desaturated_panels_and_partial_edges_interrupt_empty_votes():
    for rd, hue in enumerate((70, 108, 138), 1):
        partial = dim_board(hue, 91, 126)
        partial[107:133, 124:146] = 22
        for im in (dim_board(hue, 85, 24), partial):
            r = reader()
            settle(r, im, rd)
            assert not r.skill.empty_vote
            grade = "CBA"[rd - 1]
            assert grade not in r.skill.closed or any(t.get("q") == grade for t in r.current)
