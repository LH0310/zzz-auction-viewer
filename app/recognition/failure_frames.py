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
CRITICAL = {"quote_lost", "sampling_reset", "bid_grid", "exception", "settlement", "gift_start", "gift_stable", "second_buy"}
IMPORTANT = {"history_page", "clue_conflict", "search", "no_quote", "partial_reveal"}


def quota(flags):
    # Preserve a final 48 MiB even if repeated history and retry events
    # have already consumed their allowance on a high-resolution display.
    if CRITICAL.intersection(flags):
        return PER_MATCH
    if IMPORTANT.intersection(flags):
        return PER_MATCH * 13 // 16
    return PER_MATCH * 9 // 16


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
        "categoryCounts": audit.get("skill_counts"),
        "giftCards": list((audit.get("giftProbe") or {}).get("confirmedCards") or ()),
        "pointCategories": audit.get("point_categories"),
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
        elif not panel.get("pending") and (not panel.get("stable") or panel.get("missing")):
            yield "history_unread"
        # Even a silent missed line should leave the original page for review.
        yield "history_page"
    if a.get("search_exhausted") or a.get("refine_error"):
        yield "search"
    if (
        a.get("unstable_grid")
        or a.get("disputed_rare")
        or a.get("seam_gaps")
        or a.get("unexplainedSingles")
        or a.get("colour_gaps")
    ):
        yield "bid_grid" if phase == "bid" else "grid"
    if a.get("unverified_rare") or a.get("deferred_marks") or out.get("unpricedArt"):
        yield "unidentified"
    if any(a.get(k) for k in ("outline_conflict","value_conflict","clue_retry",
                              "rejectedAmounts","correctedAmounts","roleCorrection")):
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


class QuotaExceeded(OSError):
    pass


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
        self.busy = self.quota_skips = 0
        self.free = None
        self.next_probe = 0
        self.probe = None
        self.limit_reason = None
        self.quote = None
        self.followup = False
        self.last = {}
        self.waiting = None
        self.since = 0

    @property
    def can_capture(self):
        return self.active and self.limit_reason not in ("disk", "archive")

    def check_storage(self, now):
        """Schedule on the PNG worker, never stat a volume on the capture thread."""
        if not self.active or now < self.next_probe or (self.probe and not self.probe.done()):
            return
        self.next_probe = now + 15
        self.probe = self.pool.submit(self._probe)

    def _probe(self):
        try:
            folder = self.root
            while not folder.exists() and folder != folder.parent:
                folder = folder.parent
            self.free = shutil.disk_usage(folder).free
            if self.free <= RESERVE:
                self.limit_reason = "disk"
                return
            if self.limit_reason in ("disk", "archive"):
                # The user may have offloaded old captures while we were paused.
                self.total = self._archive_size()
                self.limit_reason = "archive" if self.total >= TOTAL else None
                if not self.limit_reason and self.error == "QuotaExceeded":
                    self.error = None
            if self.error == "StorageProbeError":
                self.error = None
        except (OSError, ValueError):
            self.error = "StorageProbeError"

    def _archive_size(self):
        if _linked(self.root):
            raise ValueError("linked archive")
        return sum(p.stat().st_size for p in self.root.glob("*/*/*") if p.is_file())

    def warning(self):
        if not self.active:
            return None
        if self.limit_reason == "disk":
            return "磁盘不足", "原图暂停 · 请留足 4 GiB"
        if self.limit_reason == "archive":
            return "存档已满", "原图暂停 · 存档达 8 GiB"
        if self.limit_reason == "match" and self.writer_game == self.game:
            return "本局限额", "本局部分原图未保存"
        if self.error and self.error != "QuotaExceeded":
            return "存图失败", "原图保存失败 · 请检查磁盘"
        if self.free is not None and self.free < RESERVE + PER_MATCH:
            return "空间偏低", "剩余空间偏低 · 请清理磁盘"
        return None

    def status(self):
        return {
            "enabled": self.active,
            "saved": self.saved,
            "dropped": self.dropped,
            "missingOriginal": self.missing,
            "error": self.error,
            "busy": self.busy,
            "quotaSkipped": self.quota_skips,
            "limit": self.limit_reason,
            "freeMiB": self.free // MIB if self.free is not None else None,
            "reserveMiB": RESERVE // MIB,
            "capturing": self.can_capture,
        }

    def reset(self):
        self._flush()
        self.previous.clear()
        self.game = None
        self.last.clear()
        self.quote = None
        self.followup = False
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
        slots = 3 if CRITICAL.intersection(meta["reasons"]) else 2
        if len(self.jobs) >= slots:
            self.busy += 1
            self.dropped += 1
            return False
        # A stalled reader must not prevent the failure from reaching disk.
        self.pending = Queue(maxsize=1)
        self.jobs.append(
            self.pool.submit(self._write, meta, frames, original, self.pending)
        )
        return True

    def observe(self, log, reader, out, phase, im, original, stamp, context):
        if not self.active:
            return
        try:
            self._observe(log, reader, out, phase, im, original, stamp, context)
        except Exception as exc:  # noqa: BLE001 - isolate each incident
            self.error = type(exc).__name__
            if isinstance(exc, QuotaExceeded):
                self.limit_reason = str(exc)
                self.quota_skips += 1
            self.dropped += 1

    def _observe(self, log, reader, out, phase, im, original, stamp, context):
        if self.game != log.id:
            self.reset()
            self.game = log.id
        if not self.game or not GAME.fullmatch(self.game):
            return
        if not self.can_capture:
            self._flush()
            self.previous.clear()
            return
        private = reader.phase == "gift" or (reader.audit.get("giftProbe") or {}).get("expected") == 3
        if private and phase in ("idle", "buy", "pub", "lot"):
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
        if reader.hero == 11:
            if phase == "gift":
                start = self.last.get((*key, "gift_start"))
                if start is None:
                    flags.append("gift_start")
                elif stamp - start >= 1.5 and (*key, "gift_stable") not in self.last:
                    flags.append("gift_stable")
            if (phase == "buy" and reader.lastRound == 1 and (*key, "second_buy") not in self.last
                    and sum(bool(c.get("given")) for c in reader.audit.get("offers") or ()) >= 2):
                flags.append("second_buy")
        if phase == "bid":
            batches = (out.get("progress") or {}).get("batches")
            previous = self.quote
            if previous and previous["round"] == reader.lastRound:
                if previous["visible"] and out.get("cap") is None:
                    flags.append("quote_lost")
                if (
                    batches is not None
                    and previous["batches"] is not None
                    and batches < previous["batches"]
                ):
                    flags.append("sampling_reset")
            self.quote = {
                "round": reader.lastRound,
                "visible": out.get("cap") is not None,
                "batches": batches
                if batches is not None
                else (previous or {}).get("batches"),
                "cap": out.get("cap"),
                "q": out.get("q"),
            }
        else:
            previous = self.quote = None
        if self.followup and original is not None:
            flags.append("original_followup")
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
            >= (1.5 if f in CRITICAL or f in ("history_conflict", "page_change") else 8)
        ]
        if fresh:
            if original is None:
                self.missing += 1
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
                previousQuote=previous,
                quote=self.quote,
                gridResumed=bool(reader.audit.get("grid_resumed")),
                original=list(original.shape[:2]) if original is not None else None,
                **identity(),
            )
            if self._queue(meta, before + [frame], original):
                self.followup = original is None
                for f in flags:
                    self.last[(*key, f)] = stamp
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
                self.total = self._archive_size()
            if self.writer_game != game:
                self.writer_game = game
                self.used = sum(
                    p.stat().st_size for p in folder.glob("*/*") if p.is_file()
                )
            budget = quota(meta["reasons"])
            self.free = shutil.disk_usage(folder).free
            limits = {"match": budget - self.used, "archive": TOTAL - self.total,
                      "disk": self.free - RESERVE}
            reason = min(limits, key=limits.get)
            limit = limits[reason]
            if limit <= 0:
                raise QuotaExceeded(reason)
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
                        raise QuotaExceeded(reason)
                    (stage / name).write_bytes(buf)
                if dest.exists():
                    raise FileExistsError
                stage.rename(dest)
            self.total += size
            self.used += size
            self.limit_reason = None
            self.saved += 1
            self.error = None
        except Exception as exc:  # noqa: BLE001 - isolate each incident
            self.error = type(exc).__name__
            if isinstance(exc, QuotaExceeded):
                self.limit_reason = str(exc)
                self.quota_skips += 1
            self.dropped += 1
