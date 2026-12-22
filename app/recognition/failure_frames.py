"""Opt-in, local-only replay of short game-client observations.

No screenshot bytes, paths or OCR text are returned to the diagnostic exporter.
The capture callback owns the original until it returns; all stored frames are
independent arrays. The writer is bounded and never waits on the reader.
"""

import json
import os
import re
import shutil
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

import cv2 as cv
from viewer_version import identity

PHASES = {"buy", "lot", "pub", "bid", "history", "settle", "gift"}
GAME = re.compile(r"\d{8}-\d{6}-[0-9a-f]{8}")
MIB = 1024**2
PER_MATCH = 256 * MIB
TOTAL = 8192 * MIB
RESERVE = 4096 * MIB


def enabled(native):
    override = os.getenv("AUCTION_FAILURE_FRAMES")
    return (
        override == "1"
        if override is not None
        else (Path(native) / "record-failures.flag").is_file()
    )


def native_copy(client):
    # Original BGR pixels, excluding window chrome. Alpha is not a color channel.
    return cv.cvtColor(client, cv.COLOR_BGRA2BGR)


def normalized(client):
    w = client.shape[1]
    bgra = cv.cvtColor(client, cv.COLOR_BGR2BGRA)
    im = cv.resize(
        bgra, (852, 480), interpolation=cv.INTER_AREA if w > 1200 else cv.INTER_LINEAR
    )
    im = cv.cvtColor(im, cv.COLOR_BGRA2BGR)
    im[463:480, 710:852] = 0
    return im


def fields(reader):
    audit = reader.audit
    return {
        "hero": reader.hero,
        "round": reader.lastRound,
        "venue": reader.venue,
        "offers": [c.get("id") for c in audit.get("offers") or ()],
        "facts": dict(reader.facts),
        "tiles": len(reader.current),
        "issue": reader.issue,
        "objects": [
            [t.get(k) for k in ("x", "y", "w", "h", "q", "c", "itemId")]
            for t in reader.current
        ],
        "history": audit.get("historyPanel"),
        "historyRows": sorted(reader.history.previous, key=str)
        if audit.get("historyPanel")
        else [],
        "complete": audit.get("complete_reveals"),
    }


def reasons(phase, reader, out):
    a = reader.audit
    if out.get("error"):
        yield "exception"
    if phase == "history":
        panel = a.get("historyPanel") or {}
        if panel.get("conflicts") or panel.get("error"):
            yield "history_conflict"
        elif not panel.get("pending") and not panel.get("stable"):
            yield "history_unread"
        # Even a silent missed line should leave the original page for review.
        yield "history_page"
    if a.get("search_exhausted") or a.get("refine_error"):
        yield "search"
    if (
        a.get("unstable_grid")
        or a.get("disputed_rare")
        or a.get("seam_gaps")
        or a.get("colour_gaps")
    ):
        yield "grid"
    if a.get("unverified_rare") or a.get("deferred_marks") or out.get("unpricedArt"):
        yield "unidentified"
    if a.get("outline_conflict") or a.get("value_conflict") or a.get("clue_retry"):
        yield "clue_conflict"
    if phase in ("buy", "pub", "lot") and (
        not a.get("offers")
        or any(not c.get("id") for c in a["offers"] if not c.get("given"))
        and not any(c.get("given") for c in a["offers"])
    ):
        yield "card_unread"
    if any(
        c.get("round") == reader.lastRound and c.get("status") in ("待核对", "部分计入")
        for c in out.get("clueLog") or ()
    ):
        yield "partial_reveal"
    if phase == "settle" and (out.get("settlementEnded") or out.get("mode") == "done"):
        yield "settlement"
    if reader.issue and not any(
        a.get(k) for k in ("mean_pending", "board_pending", "skill_transition")
    ):
        yield "reader_issue"
    if out.get("ms", 0) >= 1000:
        yield "slow_frame"


def _linked(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


class Recorder:
    def __init__(self, folder, active):
        self.root = Path(folder) / "failure-frames"
        self.active = active
        self.pool = (
            ThreadPoolExecutor(1, thread_name_prefix="failure-png") if active else None
        )
        self.total = None
        self.writer_game = None
        self.used = 0
        self.game = None
        self.previous = deque(maxlen=2)
        self.pending = None
        self.jobs = deque()
        self.saved = self.dropped = self.missing = 0
        self.error = None
        self.last = {}
        self.waiting = None
        self.since = 0

    def status(self):
        return {
            "enabled": self.active,
            "saved": self.saved,
            "dropped": self.dropped,
            "missingOriginal": self.missing,
            "error": self.error,
        }

    def reset(self):
        self._flush()
        self.previous.clear()
        self.game = None
        self.last.clear()
        self.waiting = None

    def close(self):
        self.reset()
        if self.pool:
            self.pool.shutdown(wait=True)

    def _flush(self, following=None):
        if self.pending is not None:
            self.pending.put_nowait(following)
            self.pending = None

    def _queue(self, meta, frames, original):
        while self.jobs and self.jobs[0].done():
            self.jobs.popleft()
        if len(self.jobs) >= 2:
            self.dropped += 1
            return
        # A stalled reader must not prevent the failure from reaching disk.
        self.pending = Queue(maxsize=1)
        self.jobs.append(
            self.pool.submit(self._write, meta, frames, original, self.pending)
        )

    def observe(self, log, reader, out, phase, im, original, stamp, context):
        if not self.active:
            return
        try:
            self._observe(log, reader, out, phase, im, original, stamp, context)
        except Exception as exc:  # noqa: BLE001 - isolate each incident
            self.error = type(exc).__name__
            self.dropped += 1

    def _observe(self, log, reader, out, phase, im, original, stamp, context):
        if self.game != log.id:
            self.reset()
            self.game = log.id
        if not self.game or not GAME.fullmatch(self.game):
            return
        if phase == "idle" and reader.phase == "gift":
            phase = "gift"
        if phase not in PHASES:
            self._flush()
            self.previous.clear()
            self.waiting = None
            return
        seq = log.seq + 1
        ms = round(1000 * (stamp - log.tick))
        # Freeze only already measured frames. No synthetic frames for gaps.
        frame = (seq, ms, phase, im.copy(), context)
        self._flush(frame)
        flags = list(reasons(phase, reader, out))
        key = (reader.lastRound, phase)
        if phase in ("buy", "lot", "pub", "bid") and not out.get("q"):
            if self.waiting != key:
                self.waiting, self.since = key, stamp
            elif stamp - self.since >= 3:
                flags.append("no_quote")
        else:
            self.waiting = None
        # A new page is useful even when all parsed rows appeared valid.
        if phase == "history" and self.previous and self.previous[-1][2] == "history":
            old = self.previous[-1][3][72:441, 490:805]
            if cv.absdiff(old, im[72:441, 490:805]).mean() > 8:
                flags.append("page_change")
        fresh = [
            f
            for f in flags
            if stamp - self.last.get((*key, f), -1000)
            >= (1.5 if f in ("exception", "history_conflict", "page_change") else 8)
        ]
        if fresh:
            if original is None:
                self.missing += 1
            for f in flags:
                self.last[(*key, f)] = stamp
            before = [p for p in self.previous if ms - p[1] <= 3000]
            meta = dict(
                schema=1,
                game=self.game,
                seq=seq,
                captureMs=ms,
                phase=phase,
                readMs=out.get("ms"),
                error=out.get("error"),
                mode=out.get("mode"),
                reasons=flags,
                observed=fields(reader),
                original=list(original.shape[:2]) if original is not None else None,
                **identity(),
            )
            self._queue(meta, before + [frame], original)
        self.previous.append(frame)

    def _write(self, meta, frames, original, tail):
        try:
            after = tail.get(timeout=0.45)
            if after and 0 <= after[1] - meta["captureMs"] <= 3000:
                frames.append(after)
        except Empty:
            pass
        try:
            game = meta["game"]
            folder = self.root / game
            if _linked(self.root) or _linked(folder):
                raise ValueError("linked archive")
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            if self.total is None:
                self.total = sum(
                    p.stat().st_size for p in self.root.glob("*/*/*") if p.is_file()
                )
            if self.writer_game != game:
                self.writer_game = game
                self.used = sum(
                    p.stat().st_size for p in folder.glob("*/*") if p.is_file()
                )
            # Keep room for late record pages and errors even after a noisy opening.
            priority = {
                "history_page",
                "exception",
                "settlement",
                "clue_conflict",
                "search",
            }
            budget = (
                PER_MATCH
                if priority.intersection(meta["reasons"])
                else PER_MATCH * 3 // 4
            )
            limit = min(
                budget - self.used,
                TOTAL - self.total,
                shutil.disk_usage(folder).free - RESERVE,
            )
            if limit <= 0:
                raise OSError("quota")
            dest = folder / f"{meta['seq']:07d}"
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp)
                meta["frames"] = [
                    {"seq": j, "captureMs": ms, "phase": phase, "context": ctx}
                    for j, ms, phase, _, ctx in frames
                ]
                data = json.dumps(
                    meta, ensure_ascii=False, allow_nan=False, default=str
                ).encode()
                (stage / "event.json").write_bytes(data)
                size = len(data)
                images = [(f"{j:07d}.png", pic) for j, _, _, pic, _ in frames]
                if original is not None:
                    images.append(("original.png", original))
                for name, pic in images:
                    ok, buf = cv.imencode(".png", pic, [cv.IMWRITE_PNG_COMPRESSION, 1])
                    if not ok:
                        raise ValueError("PNG")
                    size += buf.nbytes
                    if size > limit:
                        raise OSError("quota")
                    (stage / name).write_bytes(buf)
                if dest.exists():
                    raise FileExistsError
                stage.rename(dest)
            self.total += size
            self.used += size
            self.saved += 1
            self.error = None
        except Exception as exc:  # noqa: BLE001 - isolate each incident
            self.error = type(exc).__name__
            self.dropped += 1
