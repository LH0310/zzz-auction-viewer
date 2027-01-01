"""Final quote wording, chart header and disclosure rules for the native overlay."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import hud

BID = {
    "phase": "bid",
    "mode": "read",
    "cap": 5600000,
    "q": [5523800, 5921300, 6597800, 7766350],
    "hist": {"start": 0, "step": 4000000, "mass": [0.1, 0.8, 0.1], "mean": 6635686},
    "progress": {"batches": 244, "stable": True},
    "reason": "位置校准后 585.1万 · 560万被跟 76% · 获拍均值 578.0万",
    "positionCalibration": {"adjustedMean": 5851308},
    "bidEdge": {"cap": 5600000, "price": 5600000},
    "currentPrice": 7100000,
    "currentCover": None,
    "rivalJump": [0.953, 0.043, 0.004],
}


def labels(view, expanded=False, scale=1):
    before = deepcopy(view)
    draw = hud.Paint.txt
    items = []

    def record(self, x, y, text, *args, **kwargs):
        w = draw(self, x, y, text, *args, **kwargs)
        items.append((x, y, text, w))
        return w

    with patch.object(hud.HUD, "txt", record):
        image, _ = hud.paint(view, scale, expanded)
    assert view == before
    assert image.size == (round(632 * scale), round((304 if expanded else 132) * scale))
    return [t for _, _, t, _ in items], items


class BidLabels(unittest.TestCase):
    def test_goal_and_value(self):
        for scale in (0.63, 1, 1.5, 1.85):
            texts, _ = labels(BID, scale=scale)
            for t in (
                "出价上限",
                "560万",
                "长期收益优先",
                "采样稳定",
                "货值中位数",
                "659.78万",
                "现价 710万",
                "回本 —",
            ):
                self.assertIn(t, texts)
            self.assertNotIn(BID["reason"], texts)
            texts, _ = labels(BID, True, scale)
            self.assertEqual(texts.count(BID["reason"]), 1)
            self.assertIn("若下一笔由对手加价", texts)
            self.assertIn("货值中位数  P50", texts)

    def test_compact_chart_ranges(self):
        for median in (6597800, 9999990, 12345670):
            _, items = labels(dict(BID, q=[5523800, 5921300, median, 15000000]))
            header = [(x, t, w) for x, y, t, w in items if y == 51 and x >= 325]
            (x, _, a), (u, amount, b), (end, _, c) = header
            self.assertEqual(amount, hud.median_label(median))
            self.assertLess(x + a, u)
            self.assertLess(u + b, end - c)
        texts, _ = labels(
            dict(BID, progress={"batches": 5, "stable": False}, _delta=30000)
        )
        self.assertIn("采样中", texts)
        self.assertIn("+3万", texts)

    def test_no_false_advice(self):
        for other in (
            {"cap": 0},
            {"readOnly": True},
            {"partial": True},
            {"archived": True},
            {"subsetNote": "部分未读全"},
            {"mode": "stop"},
        ):
            texts, _ = labels(dict(BID, **other))
            self.assertNotIn("长期收益优先", texts)
        self.assertIn("建议停手", labels(dict(BID, cap=0))[0])
        self.assertIn("低于起拍价", labels(dict(BID, cap=0, bidEdge=None))[0])
        self.assertIn("部分未读全", labels(dict(BID, subsetNote="部分未读全"))[0])
        self.assertNotIn("货值中位数", labels(dict(BID, cellPrice={"exact": True}))[0])
        self.assertIn(
            "旧值",
            labels(dict(BID, _previous=(BID["hist"], BID["q"], False), cap=0))[0],
        )
        self.assertNotIn("货值中位数", labels(dict(BID, phase="pub"))[0])


if __name__ == "__main__":
    unittest.main()
