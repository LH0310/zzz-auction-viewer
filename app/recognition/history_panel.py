"""Read already acquired clues. The panel obscures both the grid and live bid."""
from collections import Counter
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from time import monotonic

import cv2 as cv
import numpy as np
from game_rules import CARDS, CATS, ITEMS
from .legacy import match, norm
from .clue_amount import value

SOURCES = {"公共线索": "pub", "竞拍线索": "lot", "个人线索": "buy", "抢拍线索": "gift"}
PRICES = {item[-1] for item in ITEMS}


def mode(im):
    """Check fixed game chrome before OCR. Never interpret the adjacent table tab."""
    # Coordinates on the same 852 x 480 client as the rest of the HUD.
    close = im[17:39:2, 772:803:2]
    if (close[:, :, 2] > 130).mean() < .45 or (close[:, :, 1] < 65).mean() < .65:
        return None
    for name, left in (("record", 457), ("table", 577)):
        tab = im[19:39:2, left:left+86:2]
        if ((tab[:, :, 1] > 155) & (tab[:, :, 0] < 80) & (tab[:, :, 2] > 95)).mean() > .50:
            return name
    return None


def bands(im):
    """Follow scrolled text, including two-line answers. Exclude cut rows."""
    ink = im[72:441, 495:799].max(axis=2)
    rows = (ink > 155).sum(axis=1) >= 3
    result = []
    start = None
    for y, bit in enumerate([*rows, False], 72):
        if bit and start is None:
            start = y
        if not bit and start is not None:
            if start > 73 and y < 441 and 7 <= y-start <= 16:
                result.append((start+y-1)//2)
            start = None
    return result


def identify(text):
    # Use the label, never a number from the next row or a card for sale.
    s = norm(text)
    if "?" in s:
        return None
    k = match(s)
    if not k:
        return None
    if CARDS[k]["f"] != 8:
        return k, None
    amount = value(text, k)
    if amount is None or (k in (8401, 8402) and amount not in PRICES):
        return None
    return k, amount


def agent_row(text):
    # Agent portrait rows lack the source prefix. Require the full category
    # name and an exact answer, then independently check the suffix crop.
    price = re.fullmatch(r"随机1件占格最多藏品的价值为([1-9][0-9]{0,2}(?:,[0-9]{3})+|[1-9][0-9]*)[。.]?", text)
    if price:
        amount = int(price[1].replace(",", ""))
        if amount in PRICES:
            return ("largest_price", 8402, amount)
    for cat in CATS:
        prefix = cat+"类藏品的总数量为"
        if text.startswith(prefix):
            match = re.fullmatch(r"(0|[1-9][0-9]{0,2})件[。.]?", text[len(prefix):])
            if match and int(match[1]) <= 120:
                return ("count", cat, int(match[1]))
        if text.rstrip("。.") == "显示"+cat+"类藏品的轮廓":
            return ("outline", cat, None)
        if text.rstrip("。.") == "显示"+cat+"类藏品的品质与品类信息":
            return ("graded", cat, None)


def parse(whole, detail):
    if whole[1] < .79 or detail[1] < .79:
        return None
    line = re.sub(r"\s", "", whole[0]).replace("轮廊","轮廓")
    detail_text = re.sub(r"\s","",detail[0]).replace("轮廊","轮廓")
    agent = agent_row(line)
    if agent:
        # Body crop starts partway through the source-less row. A truncated
        # number or a different category must not count as a second reading.
        suffix = detail_text.rstrip("。.")
        if "藏品的" in suffix and line.rstrip("。.").endswith(suffix):
            return agent
        return None
    if line.startswith("公共线索"):
        answer = line[4:].lstrip(":：")
        for cat in CATS:
            phrase = "已揭示"+cat+"品类下全部藏品的品质与品类"
            if answer.rstrip("。.") in (phrase,phrase+"信息") and answer == detail_text:
                return ("listed",cat,None)
    if line.startswith("已揭示"):
        # This row is a hero disclosure, not a purchase or random draw.
        name = next((c for c in CATS if line.startswith("已揭示"+c+"品类")), None)
        if name and "全部藏品" in line and "品质" in line and "全部藏品" in detail[0]:
            return ("skill", name, None)
        return None
    source = SOURCES.get(line[:4])
    if not source:
        return None
    body = line[4:].lstrip(":：")
    a, b = identify(body), identify(detail[0])
    if a is None or a != b:
        return None
    return (source, *a)


def row_starts(lines):
    return [i for i,y in enumerate(lines) if not i or y-lines[i-1]>=23]


def scan(im, read, *, newest=False):
    lines = bands(im)
    if not lines:
        return []
    # A continuation must not be treated as an independent answer. Read
    # it separately only when the heading alone cannot determine the row.
    starts = row_starts(lines)
    if newest:
        starts = starts[:2]
    boxes = [(x, lines[i]-10, right, lines[i]+10) for i in starts
             for x, right in ((491,805), (555,803))]
    words = read(im, boxes)
    result = []
    for j, i in enumerate(starts):
        y = lines[i]
        full, body = words[j*2:j*2+2]
        if i+1 < len(lines) and lines[i+1]-y < 23:
            # Both crops can already establish the complete scope before
            # the two-character continuation, whose crop is mostly blank.
            heading = parse(full,body)
            if heading and heading[0] == "listed":
                result.append(heading)
                continue
            # Wrapped answers have no second source label. Re-read the
            # continuation without removing the prefix column.
            cy = lines[i+1]
            tail, alt = read(im, [(491, cy-10, 805, cy+10), (493, cy-9, 801, cy+9)])
            if min(tail[1], alt[1]) < .78 or "线索" in tail[0]:
                continue
            full = full[0]+tail[0], full[1]
            body = body[0]+alt[0], body[1]
        entry = parse(full, body)
        # A few pixels of clipping can erase a label or a terminal digit.
        # Retry only isolated rows. Never mix OCR halves or join a neighbour.
        if (entry is None and (not i or y-lines[i-1]>=23)
                and (i+1==len(lines) or lines[i+1]-y>=23)):
            # The short highest-grade answer can lose its final Latin
            # letter in a full-width crop. A narrow retry may only confirm
            # that card, never a numeric prefix from another clue.
            grade = any("最高品质为" in norm(s) for s,_ in (full,body))
            boxes = ([(491,y-10,706,y+10),(551,y-9,718,y+9)] if grade else
                     [(487,y-11,807,y+11),(553,y-11,805,y+11)])
            alt, detail = read(im, boxes)
            entry = parse(alt, detail)
            if grade and entry and entry[1] != 8001:
                entry = None
            # A second crop cannot override a confident disagreement.
            if entry:
                line = re.sub(r"\s","",full[0])
                source = SOURCES.get(line[:4])
                if entry[0] in ("count","outline","graded","listed","largest_price"):
                    prior_agent = agent_row(line)
                    if full[1] >= .79 and prior_agent and prior_agent != entry:
                        entry = None
                elif full[1] >= .79 and source and source != entry[0]:
                    entry = None
                elif entry[0] != "skill":
                    for text, confidence in ((line[4:].lstrip(":："),full[1]),body):
                        prior = identify(text) if confidence >= .79 else None
                        if prior and prior != entry[1:]:
                            entry = None
                            break
        if entry:
            result.append(entry)
    return result


# Single private OCR engine. A delayed read must never touch the live reader's
# mutable OCR cache, current frame, or a different match's receipt book.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="auction-history")


@lru_cache(1)
def _engine():
    from .legacy import RapidOCR
    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1, rec_batch_num=12)


def _page(im, newest=False):
    from .screen import read_regions
    started = monotonic()
    memo = {}
    def read(image, boxes):
        return read_regions(image, boxes, "history", memo, _engine())
    rows = scan(im, read, newest=newest)
    return rows, round((monotonic() - started) * 1000)


def _same(current, old):
    diff = cv.absdiff(current, old)
    return diff.mean() < 2 and np.count_nonzero(diff > 38) < 6


class History:
    """Separate per-round receipts from a list with no reliable round numbers."""
    def __init__(self):
        self.previous = set()
        self.confirmed = set()
        self.skills = set()
        self.counts = {}
        self.outlines = set()
        self.graded = set()
        self.open = False
        self.quick_reads = 0
        self.pending = None
        self.sample = None
        self.recognized = None

    def poll(self, im, audit):
        """Accept independent reads only while the same page is still visible."""
        self.open = True
        region = im[72:441, 487:807]
        if self.sample is not None:
            if _same(region, self.sample):
                return self.recognized
            self.previous.clear()
        self.sample = self.recognized = None
        if self.pending is not None:
            future, original = self.pending
            if not future.done():
                audit["historyPanel"] = dict(pending=True)
                return None
            self.pending = None
            if _same(region, original):
                if future.exception() is not None:
                    audit["historyPanel"] = dict(error=type(future.exception()).__name__)
                    self.previous.clear()
                    return None
                rows, ms = future.result()
                audit["historyOcrMs"] = ms
                if self.quick_reads < 2 and len(bands(im)) > 4:
                    self.quick_reads += 1
                    audit["historyNewest"] = True
                    return rows
                if rows and set(rows) == self.previous and len(rows) == len(row_starts(bands(im))):
                    self.sample = original
                    self.recognized = rows
                return rows
            self.previous.clear()
            self.quick_reads = 0
        # The game prepends new clues. Prioritize two independent reads of
        # the newest entries, then scan every row. Never cache a partial page.
        newest = self.quick_reads < 2 and len(bands(im)) > 4
        self.pending = _worker.submit(_page, im.copy(), newest), region.copy()
        audit["historyPanel"] = dict(pending=True)
        return None

    def read(self, im, read):
        # Freeze the comparison image, never chase small per-frame changes.
        # Only reuse a complete, already confirmed page. An unresolved row
        # must remain eligible for OCR on later frames.
        region = im[72:441, 487:807]
        if self.sample is not None:
            diff = cv.absdiff(region, self.sample)
            if diff.mean() < 2 and np.count_nonzero(diff > 38) < 6:
                return self.recognized
        rows = scan(im, read)
        if rows and set(rows) == self.previous and len(rows) == len(row_starts(bands(im))):
            self.sample = region.copy()
            self.recognized = rows
        else:
            self.sample = self.recognized = None
        return rows

    def close(self):
        self.quick_reads = 0
        if self.pending is not None:
            self.pending[0].cancel()
            self.pending = None
        if self.open:
            self.sample = self.recognized = None
            self.previous.clear()
            self.open = False

    def observe(self, reader, entries):
        # Two crops per line, then agreement in two consecutive frames.
        # Never invent a round, opponent, item, fee, or award from list order.
        entries = {x for x in entries if x[0] != "largest_price" or reader.hero == 4}
        counts = Counter(k for src, k, amount in entries if amount is not None)
        current = {x for x in entries if x[2] is None or counts[x[1]] == 1}
        stable = current & self.previous
        self.previous = current
        self.open = True
        audit = dict(rows=len(entries), stable=len(stable), recovered=[], conflicts=[])
        for src, k, amount in sorted(stable):
            if src == "listed":
                self.skills.add(k)
                continue
            if src in ("count", "outline", "graded"):
                if reader.hero == 12 and src == "outline" and k in ("珠宝饰品","收藏纪念"):
                    self.outlines.add(k)
                elif reader.hero == 1 and src == "graded":
                    self.graded.add(k)
                elif reader.hero == 3 and k == "收藏纪念":
                    if src == "count":
                        if k in self.counts and self.counts[k] != amount:
                            audit["conflicts"].append(k)
                        elif k not in self.counts:
                            self.counts[k] = amount
                            audit["skillCount"] = [k,amount]
                    elif src == "outline":
                        self.outlines.add(k)
                    else:
                        self.graded.add(k)
                continue
            if src == "skill":
                if reader.hero == 5:
                    self.skills.add(k)
                continue
            if src == "gift":
                # The local seat is 1. Do not infer ownership from the
                # character, the history title or the opponent's portrait.
                rd = reader.lastRound
                seat = reader.initiator
                locked = reader.gift_locked
                private = any(v[0] == rd for v in locked.values())
                if (rd not in (2,3,4) or seat not in (None,1)
                        or reader.rush_confirmed or not (private or seat==1)):
                    continue
                if amount is None or not reader.accept_amount(k,amount):
                    continue
                if k in reader.facts and reader.facts[k]!=amount:
                    audit["conflicts"].append(k)
                    continue
                if k not in locked and len(locked)>=(3 if reader.hero==11 else 1):
                    continue
                if k not in reader.facts:
                    reader.facts[k]=amount
                    reader.received[k]=(src,rd)
                    audit["recovered"].append(k)
                reader.book.confirm((src,rd),k,amount)
                locked[k]=(rd,k,amount)
                self.confirmed.add((src,k,amount))
                continue
            if amount is not None:
                if k in reader.facts and reader.facts[k] != amount:
                    audit["conflicts"].append(k)
                    continue
                old = [slot for slot in reader.book.entries if slot[0] == src and slot[2] == k]
                if k not in reader.facts:
                    if not reader.accept_amount(k, amount):
                        continue
                    reader.facts[k] = amount
                    reader.received[k] = old[0][:2] if len(old)==1 else ("history", None)
                    audit["recovered"].append(k)
                if len(old)==1:
                    reader.book.confirm(old[0][:2], k, amount)
            self.confirmed.add((src,k,amount))
        if "historyOcrMs" in reader.audit:
            audit["ocrMs"] = reader.audit["historyOcrMs"]
        if reader.audit.get("historyNewest"):
            audit["newestOnly"] = True
        reader.audit['historyPanel'] = audit
        return audit

    def labels(self, book, name, format_value):
        acquired = {(p, k) for p, _, k in book.entries}
        skills = [f"技能 · {c} {n} 件" for c,n in sorted(self.counts.items())]
        skills.extend("技能 · "+c+"轮廓" for c in sorted(self.outlines))
        skills.extend("技能 · "+c+"品质与品类" for c in sorted(self.graded))
        return skills + [("技能 · " if p == "largest_price" else "记录 · ")+name(k)+(" "+format_value(k,v) if v is not None else "")
                for p,k,v in sorted(self.confirmed) if (p,k) not in acquired]
