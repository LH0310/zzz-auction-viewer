"""Exercise first launch with no user profile or running game."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import bid_welcome
from adaptive import preferences
from decision.bid_preference import LABELS


def test_first_run():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "preferences.json"
        assert bid_welcome.needs_choice(path)
        for text in (
            "{",
            "null",
            '{"alpha":75}',
            '{"bidPreference":[]}',
            '{"bidPreference":"old"}',
        ):
            path.write_text(text)
            assert bid_welcome.needs_choice(path)
        for mode in [*LABELS, "skip"]:
            path.write_text('{"alpha":75,"sound":false}')
            prefs = preferences(path)
            viewer = NS(welcome=True)

            def choose(key, value):
                prefs[key] = value
                path.write_text(json.dumps(prefs))
                viewer.welcome = False

            viewer.choose = choose
            assert not bid_welcome.select(viewer, "exit")
            assert bid_welcome.select(viewer, ("welcome", mode))
            assert not bid_welcome.needs_choice(path)
            bid_welcome.select(viewer, ("welcome", "return"))
            saved = preferences(path)
            assert saved["bidPreference"] == ("return" if mode == "skip" else mode)
            assert saved["alpha"] == 75 and not saved["sound"]


def test_idle_only():
    v = NS(
        welcome=True,
        rounds=NS(active=False, candidate=None),
        strip=NS(menu=None),
        latest=dict(title="等待《绝区零》", mode="wait"),
        feed=NS(error=""),
        note="",
    )
    assert bid_welcome.visible(v)
    for obj, key, val in [
        (v.rounds, "active", True),
        (v.rounds, "candidate", "buy"),
        (v.strip, "menu", (True,)),
        (v, "welcome", False),
        (v.feed, "error", "capture"),
    ]:
        prev = getattr(obj, key)
        setattr(obj, key, val)
        assert not bid_welcome.visible(v)
        setattr(obj, key, prev)
    v.latest["phase"] = "bid"
    assert not bid_welcome.visible(v)
    v.latest = dict(title="等待下一局", mode="done")
    assert not bid_welcome.visible(v)


def test_controls():
    for scale in (0.8, 1, 1.5):
        image, buttons = bid_welcome.paint(scale)
        assert image.size == (round(632 * scale), round(304 * scale))
        assert {b[-1] for b in buttons} == {
            "exit",
            *(("welcome", mode) for mode in [*LABELS, "skip"]),
        }
        for i, (x, y, w, h, cmd) in enumerate(buttons):
            assert 0 <= x < x + w <= 632 and 0 <= y < y + h <= 304
            for a, b, c, d, _ in buttons[:i]:
                assert x + w < a or a + c < x or y + h < b or b + d < y


if __name__ == "__main__":
    test_first_run()
    test_idle_only()
    test_controls()
