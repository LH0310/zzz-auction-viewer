"""One-frame timing-independent OCR. Crop caches are owned by the session."""

import numpy as np
from scan import cv
from recognition.livebid import unchanged, zero_fee
from .legacy import crop, ocr
from .numbers import money
from .cards import PUBLIC_RETRY, RESULT_BOXES
from game_rules import MAX_SPENT_READING


def stage(im, matchers, receipt_titles):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    a, b, c, d, e, f, h = [m(g) for m in matchers]
    if f > 0.62 and (h > 0.35 or (f > 0.85 and max(m(g) for m in receipt_titles) > 0.80)):
        return "settle"
    if d > 0.58 and e > 0.78:
        return "bid"
    vals = [a, b, c]
    if max(vals) > 0.805 and max(vals) - sorted(vals)[-2] > 0.032 and e < 0.85:
        return ["buy", "pub", "lot"][int(np.argmax(vals))]
    return "idle"


def sale_banner(im):
    """0 live, 1 possible fade, 2 sold. The HUD stays visible behind the strip."""
    # Two frame-wide edges move outwards as the winning player slides in.
    # Sample every fourth column so live bidding pays very little for the guard.
    def seam(start, stop):
        g = im[start:stop+2, ::4, 1].astype(np.int16)
        return np.max(np.mean(np.abs(g[2:] - g[:-2]) > 20, axis=1)) > .73
    if not seam(158, 184) or not seam(280, 308):
        return 0
    # Gold 拍品成交 title above the full-width banner. Other full-width
    # transitions and early frames without the title must never latch.
    b, g, r = np.moveaxis(im[132:162, 378:467].astype(np.int16), 2, 0)
    return 2 if np.count_nonzero((r > 155) & (r-b > 78) & (g-b > 30)) > 350 else 1


def warm_ocr(engine):
    # The analyzer owns the session. Initialize common recognition widths
    # before accepting live frames, without seeding a single OCR cache entry.
    for w,h,n in ((65,26,1),(211,21,3),(51,21,5)):
        ocr(engine,[np.zeros((h,w,3),np.uint8) for _ in range(n)])


def read_regions(im, boxes, phase, memo, engine, stats=None):
    # Compare against the last OCR input, not the last frame. Do not allow
    # a series of small deltas to hide a full digit change.
    # Gift rows and public reveals can alternate between identical pixel
    # variants during animation. Only reuse a high-confidence byte match.
    variants_phase = phase in ("pub", "gift", "idle", "lot")
    batch = []
    indexes = []
    out = [None] * len(boxes)
    for i, b in enumerate(boxes):
        x, y, r, h = b
        raw = im[y:h, x:r]
        price = phase == "lot" and 628 <= x < 670 and 690 <= r <= 700
        # Exact, bounded recent variants of each price crop. Switching
        # highlights can alternate between identical prior pixel states.
        # Never apply the fuzzy unchanged() test to a price or clock.
        prev = memo.get(b)
        # Repeated menu highlights can alternate between exact crops.
        # Do not include the clock, and keep the existing lot cache separate.
        buy = phase == "buy" and x >= 590
        if stats is not None:
            stats["regions"] = stats.get("regions", 0) + 1
        if prev is not None and (
            np.array_equal(raw, prev[0])
            or (phase in ("bid", "buy", "lot", "pub") and prev[1][1] >= 0.80
                and not price
                and b not in ((410,20,438,38),(409,18,439,41),(416,20,433,38))
                and b not in PUBLIC_RETRY and b not in RESULT_BOXES
                and unchanged(raw, prev[0]))
        ):
            out[i] = prev[1]
        else:
            if buy:
                hit = memo.get(("buy", b), {}).get(raw.tobytes())
                if hit is not None:
                    out[i] = hit
                    if stats is not None:
                        stats["buyReuse"] = stats.get("buyReuse", 0) + 1
                    continue
            if price:
                variants = memo.setdefault(("prices", b), {})
                key = raw.tobytes()
                if key in variants:
                    out[i] = variants[key]
                    if stats is not None:
                        stats["priceReuse"] = stats.get("priceReuse", 0) + 1
                    continue
                if stats is not None:
                    stats["priceMiss"] = stats.get("priceMiss", 0) + 1
            if variants_phase and not price and x >= 590:
                hit = memo.get(("exact", b), {}).get(raw.tobytes())
                if hit is not None:
                    out[i] = hit
                    if stats is not None:
                        stats["exactReuse"] = stats.get("exactReuse", 0) + 1
                    continue
            indexes.append((i, b, raw.copy(), price))
            batch.append(crop(im, b))
    if batch:
        if stats is not None:
            stats["decoded"] = stats.get("decoded", 0) + len(batch)
        for (i, b, raw, price), pair in zip(indexes, ocr(engine, batch)):
            if price and pair[1] >= .92:
                variants = memo["prices", b]
                if len(variants) >= 4:
                    variants.pop(next(iter(variants)))
                variants[raw.tobytes()] = pair
            if phase == "buy" and b[0] >= 590 and pair[1] >= .92:
                variants = memo.setdefault(("buy", b), {})
                if len(variants) >= 4:
                    variants.pop(next(iter(variants)))
                variants[raw.tobytes()] = pair
            if variants_phase and not price and b[0] >= 590 and pair[1] >= .92:
                variants = memo.setdefault(("exact", b), {})
                if len(variants) >= 3:
                    variants.pop(next(iter(variants)))
                variants[raw.tobytes()] = pair
            memo[b] = (raw, pair)
            out[i] = pair
    return out


def read_expense(im, word, *, paid_seen, phase, user_zero, read, audit, maximum=MAX_SPENT_READING):
    amount = money(word)
    # A numeric amount always outranks a zero guess. Do not let a subsequent
    # missing digit turn a previously positive total back into zero.
    if amount and amount % 100 == 0 and amount <= maximum and word[1] >= 0.72:
        audit["fee_source"] = "positive"
        return amount
    ok, score, glyph = zero_fee(im)
    audit.update(zero_field=score, zero_digit=glyph)
    if not paid_seen and amount in (None, 0) and ok:
        audit["fee_source"] = "zero_shape"
        return 0
    # Retry a tight numeric region when there are multiple visible digits.
    # Never turn an empty or occluded crop into an automatic zero.
    if phase == "bid" and not ok:
        zone = im[75:90, 689:718]
        if np.count_nonzero(zone.min(2) > 155) > 10:
            tight = read(im, [(650, 71, 717, 92)])[0]
            alt = money(tight)
            if alt and alt <= maximum and alt % 100 == 0 and tight[1] >= 0.92:
                audit["fee_source"] = "digits"
                return alt
    if phase == "bid" and not paid_seen and amount in (None, 0) and user_zero:
        audit["fee_source"] = "confirmed_zero"
        return 0
    audit["fee_source"] = "unknown"
    return None
