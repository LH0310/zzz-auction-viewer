import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
from desktop_core import Rounds
from game_rules import WEALTHY
from reader import Reader
from recognition import failure_frames as ff
from replay_failures import image, replay


def test_archive():
    src = np.zeros((480, 852, 3), np.uint8)
    src[17:39, 772:803] = (5, 15, 185)
    src[19:39, 457:543] = (0, 207, 160)
    src[84:95, 495:750] = 220
    src[-10:, -30:] = 145
    big = cv.resize(src, (2560, 1440), interpolation=cv.INTER_NEAREST)
    buffer = cv.cvtColor(big, cv.COLOR_BGR2BGRA)
    raw = ff.native_copy(buffer)
    buffer[:] = 0
    im = ff.normalized(raw)
    assert not im[-1, -1].any()
    log = SimpleNamespace(id="20261222-112233-12abcd34", seq=0, tick=0)
    reader = Reader()
    reader.lastRound = 1
    context = {
        "role": "auto",
        "reach": "auto",
        "round": 1,
        "venue": WEALTHY.name,
        "hero": None,
    }
    with (
        TemporaryDirectory() as tmp,
        patch.dict(os.environ, AUCTION_FAILURE_FRAMES="0"),
    ):
        assert not ff.enabled(tmp)

        def send(phase, err=False):
            rec.observe(
                log,
                reader,
                {"error": "ValueError" if err else None, "q": [1]},
                phase,
                im,
                raw,
                log.seq * 0.1,
                context,
            )
            log.seq += 1

        rec = ff.Recorder(tmp, False)
        send("buy", True)
        rec.close()
        rec = ff.Recorder(tmp, True)
        send("idle", True)
        send("bid")
        send("bid")
        assert not rec.root.exists()
        reader.audit["historyPanel"] = {"stable": 0}
        send("history")
        send("history")
        rec.reset()
        send("history")
        rec.close()
        assert rec.saved == 2, rec.status()
        events = sorted(rec.root.rglob("event.json"))
        assert len(events) == 2
        event = events[0]
        assert np.array_equal(image(event.parent / "original.png"), big)
        meta = json.loads(event.read_bytes())
        assert [f["seq"] for f in meta["frames"]] == [3, 4, 5, 6]
        assert len(json.loads(events[1].read_bytes())["frames"]) == 1
        assert "history_unread" in meta["reasons"]
        meta["observed"]["hero"] = 12345
        event.write_text(json.dumps(meta))
        result = replay(event, original=True)
        assert result["inputMatches"] and result["reads"][2]["hero"] != 12345
        assert result["reads"][2]["phase"] == "history", result["reads"]
        import sys
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
            from verify_vision import check_incidents
        labels = rec.root / "expected.json"
        name = str(event.parent.relative_to(rec.root))
        labels.write_text(json.dumps({name: {"phase": "history"}}))
        check_incidents(rec.root)
        labels.write_text(json.dumps({name: {"hero": 12345}}))
        try:
            check_incidents(rec.root)
        except AssertionError as exc:
            assert "hero expected" in str(exc)
        else:
            raise AssertionError("Accepted an incorrect incident label")
        with patch.object(ff, "RESERVE", 10**20):
            rec = ff.Recorder(tmp, True)
            send("lot", True)
            rec.close()
            assert rec.dropped == 1 and rec.saved == 0 and rec.error
        assert len(list(rec.root.rglob("event.json"))) == 2


def test_exception():
    with TemporaryDirectory() as tmp:
        r = Rounds(Reader(), tmp)
        r.archive = ff.Recorder(tmp, True)
        im = np.zeros((480, 852, 3), np.uint8)
        with (
            patch.object(r.reader, "stage", return_value="buy"),
            patch.object(r.reader, "read", side_effect=ValueError),
        ):
            r.feed(im)
            r.feed(im, original=im)
        r.close("manual")
        r.archive.close()
        assert r.archive.saved == 1, r.archive.status()
        event = json.loads(next(Path(tmp).rglob("event.json")).read_bytes())
        assert event["seq"] == 1 and "exception" in event["reasons"]


def test_bid_reserve():
    reader = Reader()
    reader.lastRound = 4
    log = SimpleNamespace(id="20261222-112233-12abcd34", seq=0, tick=0)
    im = np.zeros((480, 852, 3), np.uint8)
    with TemporaryDirectory() as tmp:
        rec = ff.Recorder(tmp, True)
        rec.writer_game = log.id
        rec.used = ff.quota(["history_page"])

        def frame(phase, cap=None, n=None):
            view = {
                "cap": cap,
                "progress": {"batches": n},
                "q": [1] if cap is not None else None,
            }
            rec.observe(log, reader, view, phase, im, im, log.seq * 0.1, {})
            log.seq += 1

        frame("history")
        frame("bid", 11600000, 49)
        frame("bid")
        frame("bid", 12100000, 0)
        rec.close()
        assert rec.saved == 2 and rec.quota_skips == 1, rec.status()
        loss, reset = [
            json.loads(f.read_bytes()) for f in sorted(rec.root.rglob("event.json"))
        ]
        assert (
            "quote_lost" in loss["reasons"] and loss["previousQuote"]["batches"] == 49
        )
        assert "sampling_reset" in reset["reasons"] and reset["quote"]["batches"] == 0


def test_low_disk_recovery_and_multi_gift():
    reader = Reader()
    reader.hero = 11
    reader.lastRound = 2
    reader.phase = "gift"
    reader.audit["giftProbe"] = dict(expected=3, confirmedCards=[7003])
    log = SimpleNamespace(id="20261223-001950-52f9366d", seq=0, tick=0)
    im = np.zeros((480, 852, 3), np.uint8)
    with TemporaryDirectory() as tmp:
        rec = ff.Recorder(tmp, True)
        with patch.object(ff.shutil, "disk_usage", return_value=SimpleNamespace(free=3*1024**3)):
            rec.check_storage(0)
            rec.probe.result()
            assert rec.status()["limit"] == "disk" and rec.warning() and not rec.can_capture
            rec.observe(log, reader, {}, "idle", im, im, 1., {})
            assert not rec.root.exists()
        rec.check_storage(16)
        rec.probe.result()
        assert rec.can_capture and not rec.warning()
        for seq, stamp in enumerate([95.875, 96.234, 97.5, 98.0, 104.0]):
            log.seq = seq
            rec.observe(log, reader, {}, "idle", im, im, stamp, {})
        rec.close()
        events = [json.loads(p.read_bytes()) for p in sorted(rec.root.rglob("event.json"))]
        assert [e["reasons"] for e in events] == [["gift_start"], ["gift_stable"]], rec.status()
        assert all(e["observed"]["giftCards"] == [7003] and e["original"] for e in events)
        assert len(list(rec.root.rglob("original.png"))) == 2


if __name__ == "__main__":
    test_low_disk_recovery_and_multi_gift()
    test_bid_reserve()
    test_archive()
    test_exception()
    print("PASS failure recording and original-pixel replay")
