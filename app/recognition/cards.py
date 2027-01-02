"""Read the menu as shown. Ownership and multi-frame confirmation happen later."""

from dataclasses import dataclass
import re
from recognition.fields import price_boxes, price_pair, split_number
from game_rules import CARDS, CATS
from .legacy import CARD_TITLES, match, norm, value, skill, category
from .numbers import money
from .clue_amount import answer_from_lines
from .history_panel import identify, PRICES


# Separate from the menu crops. A result can fade in with very little
# change to the label, so only reuse these regions on identical pixels.
PUBLIC_RETRY = ((596, 108, 812, 128), (596, 125, 712, 145),
                (600, 110, 814, 129), (600, 126, 705, 144))


def retry_public_mean(im, k, read, audit):
    words = read(im, list(PUBLIC_RETRY))
    values = []
    for (head, confidence), (tail, quality) in zip(words[::2], words[1::2]):
        if confidence < .80 or match(norm(head)) != k or "?" in norm(head):
            continue
        if "。" in head:
            tail = ""
        elif quality < .75 or not tail.strip().endswith("。"):
            continue
        if "?" in norm(tail):
            continue
        amount = answer_from_lines(head, tail, k)
        if amount is not None:
            values.append(amount)
    audit["public_mean_retry"] = dict(id=k, reads=len(values), conflict=len(set(values)) > 1)
    if len(values) == 2 and values[0] == values[1]:
        return values[0]


# Only a green, already acquired slot qualifies. Tight and loose crops
# must agree. These boxes use exact-pixel caching, including in auctions.
def retry_boxes(slot):
    offset = 96 * slot
    return tuple((x, y + offset, r, b + offset) for x, y, r, b in (
        (596, 108, 813, 128), (596, 124, 750, 145),
        (601, 110, 812, 129), (600, 126, 748, 144)))


def wrapped_boxes(slot):
    # Keep the end of a short wrapped answer away from the green checkmark.
    y = 96 * slot
    return tuple((x, t+y, r, b+y) for x,t,r,b in (
        (599,109,804,127), (598,125,647,145),
        (598,108,808,127), (598,126,658,143)))


RESULT_BOXES = frozenset(b for slot in range(3)
                         for b in retry_boxes(slot) + wrapped_boxes(slot))


def wrapped_result(im, slot, expected, top, read, audit=None):
    """Read both halves twice, without inferring category names from icons."""
    label = norm(top)
    category = expected is None and label.startswith(("已揭示","已提示")) and "品类下全部" in label
    amount_prefix = (expected is not None and (expected == 8002 or 8300 <= expected < 8600)
                     and re.search(r"为\s*(\d{1,3})\s*[,，、。.．]\s*[一—-]?\s*$", top))
    if not (category or amount_prefix) or "?" in label:
        return
    words = read(im, list(wrapped_boxes(slot)))
    # A number visible below an apparent full stop rules out accepting
    # the first row alone, even if the narrow crops cannot agree yet.
    if (audit is not None and amount_prefix and "。" in top
            and any(q >= .80 and re.search(r"\d", line) for line,q in words[1::2])):
        audit.setdefault("amount_continuation", []).append(slot + 1)
    answers = []
    for (head,h), (tail,t) in zip(words[::2], words[1::2]):
        if min(h,t) < .80 or not tail.strip().endswith(("。", ".")):
            return
        if category:
            text = norm(head + tail)
            hit = re.fullmatch(r"已揭示(.+)品类下全部藏品的品质与品类信息", text)
            if not hit:
                return
            names = tuple(c for c in CATS if c in hit[1])
            if len(names) not in (1,2) or sum(map(len,names)) != len(hit[1]):
                return
            if not all(c in label for c in names):
                return
            answers.append((5000+len(names), None, names))
        else:
            wrapped = split_number(head,tail)
            # A thousands separator at the edge is often read as 。. Only
            # trust the shifted crops if both see the separator and tail.
            if (not wrapped or match(norm(head)) != expected
                    or not wrapped.startswith("为"+amount_prefix[1]+",")):
                return
            amount = value(wrapped,expected)
            if amount is None:
                return
            answers.append((expected, amount, ()))
    if len(answers) == 2 and answers[0] == answers[1]:
        return answers[0]


def category_picture(text):
    # The answer may name the category instead of repeating the question.
    from game_rules import CATS
    text = norm(text)
    return next((c for c in CATS if text in (
        f"已揭示{c}品类下全部藏品的完整信息", f"已揭示{c}品类下所有藏品的完整信息")),None)


def retry_result(im, slot, expected, read, audit):
    words = read(im, list(retry_boxes(slot)))
    hits = []
    categories = []
    for (head, conf), (tail, quality) in zip(words[::2], words[1::2]):
        if conf < .78 or "?" in norm(head):
            continue
        text = head
        if "。" not in head and quality >= .75 and tail.strip():
            if "?" in norm(tail):
                continue
            wrapped = split_number(head, tail)
            if wrapped:
                text = head.rsplit("为", 1)[0] + wrapped
            else:
                text += tail
        category = category_picture(text)
        if category and expected in (None,5004):
            categories.append(category)
            continue
        result = identify(text)
        if not result or expected and expected != result[0]:
            continue
        # A cropped amount ending in a prefix is not a completed answer.
        if result[1] is not None and not text.strip().endswith(("。","格","件","级","币")):
            continue
        hits.append(result)
    audit.setdefault("clue_retry", []).append(dict(
        slot=slot+1, expected=expected, count=len(hits), conflict=len(set(hits))>1))
    if len(categories)==2 and categories[0]==categories[1]:
        audit["picture_category"]=categories[0]
        return 5004,None
    if len(hits) == 2 and hits[0] == hits[1]:
        return hits[0]


@dataclass(frozen=True)
class Menu:
    offers: list
    paid_word: tuple
    bought: tuple
    title: int | None
    confidence: list

    @property
    def rows(self):
        return [(c["id"], c["price"], c["given"]) for c in self.offers]


def read_amount(im, i, t, k, top, lower, read, facts, audit):
    if not k or CARDS[k]["f"] != 8:
        return

    def parse(text):
        if not re.search(r"[,，]\s*[一-]", text):
            return value(text, k)

    wrapped = split_number(top[0], lower[0]) if lower[1] > 0.60 else None
    if wrapped:
        audit.setdefault("wrapped_amount", []).append(k)
        return value(wrapped, k)
    cut = bool(re.search(r"为\s*\d{1,3}(?:[,，、][一—-]?|[一—-])\s*$", top[0]))
    amount = None if cut else parse(t)
    if amount is not None or k in facts or "？" in t or "?" in t:
        return amount
    # A clipped second line on a private card must not have to wait for the
    # phase transition. Require a matching label and an unambiguous value.
    y = 96 * i
    words = read(im, [(599, 111 + y, 808, 126 + y), (600, 126 + y, 677, 141 + y)])
    (head, h), (low, l) = words
    if h < 0.68 or not head:
        return
    alt = head + (low if l > 0.61 and "。" not in head and len(norm(head)) >= 12 else "")
    if (match(norm(alt)) or match(norm(head))) != k:
        return
    wrapped = split_number(head, low) if l > 0.61 else None
    if wrapped:
        return value(wrapped, k)
    if cut:
        return
    return parse(alt)


def wrapped_largest_title(im, slot, key, top, lower, read):
    """15007 can wrap just 类, which often disappears in the full-width crop."""
    if key not in (None, 15008) or top[1] < .80:
        return key
    if lower[1] > .55 and len(norm(lower[0])) > 1:
        return key
    # 15008 ends in 品质和品类 too, but has no word before 品质.
    # Never infer the outline from the suffix alone.
    han = r"[\u4e00-\u9fff]"
    pattern = rf"{han}{{0,4}}1件占格最多{han}品的({han}{{1,2}})品质{han}品类?"
    hit = re.fullmatch(pattern, norm(top[0]))
    if not hit:
        return key
    if hit[1].startswith("轮"):
        return 15007
    # A long title classified as the shorter card needs independent
    # support. Shift the crop one pixel; abstain on an ambiguous reread.
    y = 109 + 96 * slot
    text, confidence = read(im, [(599, y, 809, y + 21)])[0]
    retry = re.fullmatch(pattern, norm(text))
    if confidence >= .80 and retry and retry[1].startswith("轮"):
        return 15007
    return None


def retry_private_title(im, slot, read):
    """Re-read only this slot. Never use another round or guess from the fee."""
    y=96*slot
    boxes=[(left,top+y,right,bottom+y) for left,top,right,bottom in (
        (595,106,814,130),(595,126,814,147),
        (600,108,812,132),(600,127,812,149))]
    words=read(im,boxes)
    if len(words)!=4:return None
    votes=[]
    for (line,conf),(extra,more) in (words[:2],words[2:]):
        if conf<.80:return None
        title=norm(line)
        texts=[title]
        if len(title)>=11 and more>=.75 and len(norm(extra))>=2:
            texts.insert(0,title+norm(extra))
        # Require a complete known label on both crops. A common prefix
        # alone is unsafe for cards with different reveal counts.
        ids={k for text in texts if (k:=match(text)) in CARDS and CARD_TITLES.get(k)==text}
        if len(ids)!=1:return None
        votes.append(ids.pop())
    return votes[0] if votes[0]==votes[1] else None


def observe(im, phase, hero, read, mark, facts, audit, *, public_ids=()):
    count = 1 if phase == "pub" else 3
    topboxes = [(598, 109 + 96 * j, 809, 130 + 96 * j) for j in range(count)]
    tops = read(im, topboxes)
    given_flags = [bool(mark(im, i)) for i in range(count)]
    if not any(given_flags) and not any(score > 0.48 and len(norm(text)) >= 3 for text, score in tops):
        return None
    # During the public-to-lot animation only the old public title is
    # visible. Do not OCR six absent buttons or treat it as a new receipt.
    if (phase == "lot" and public_ids and tops[0][1] >= .8
            and match(norm(tops[0][0])) in public_ids
            and not any(given_flags[1:])
            and all(len(norm(t)) < 3 for t, _ in tops[1:])):
        audit["public_fade"] = True
        return None
    double = [i for i, (t, q) in enumerate(tops) if len(norm(t)) >= 13 and "。" not in t]
    more = read(im, [(598, 127 + 96 * i, 809, 146 + 96 * i) for i in double])
    lowers = dict(zip(double, more))
    price_slots = [i for i in range(count) if phase == "lot" or (phase == "buy" and not given_flags[i])]
    price_words = read(im, [box for i in price_slots for box in price_boxes(im, i)])
    prices = {i: price_words[2 * j : 2 * j + 2] for j, i in enumerate(price_slots)}
    fields = [(596, 70, 751, 94)]
    if not hero:
        fields.append((28, 103, 130, 126))
    check_buy = phase == "buy" and not any(given_flags)
    if check_buy:
        fields.append((612, 401, 718, 421))
    words = read(im, fields)
    paid_word = words[0]
    skill_word = words[1] if not hero else ("", 0)
    bought = words[-1] if check_buy else ("", 0)
    offers = []
    for i in range(count):
        top, lower, pr = tops[i], lowers.get(i, ("", 0)), prices.get(i, ("", 0))
        t = top[0]
        if len(norm(t)) >= 13 and "。" not in t and lower[1] > 0.55 and len(norm(lower[0])) >= 2:
            t += lower[0]
        k = (match(norm(t)) or match(norm(top[0]))) if top[1] > 0.48 else None
        if phase == "buy" and k in (None, 15008):
            k = wrapped_largest_title(im, i, k, top, lower, read)
            if k == 15007:
                audit["wrapped_largest_slot"] = i + 1
        given = given_flags[i]
        cost = price_pair(*pr, lot=phase=="lot") if i in prices else None
        if i in prices and not cost:
            # Retry just this field. Never overrule contradictory numbers
            # with a majority of overlapping crops.
            amounts = [money(w) for w in pr]
            if len({n for n in amounts if n}) <= 1:
                left = price_boxes(im, i)[0][0]
                y = i * 96
                other = read(im, [(left + 1, 175 + y, 695, 194 + y)])[0]
                amounts.append(money(other))
                if len({n for n in amounts if n}) == 1:
                    cost = price_pair(pr[0], other, lot=phase=="lot") or price_pair(pr[1], other, lot=phase=="lot")
            audit.setdefault("price_recheck", []).append(
                dict(
                    slot=i + 1,
                    values=amounts,
                    confidence=[round(float(w[1]), 2) for w in pr],
                    accepted=cost,
                )
            )
        recovered = None
        named = ()
        if given:
            result = wrapped_result(im, i, k, top[0], read, audit)
            if result:
                k, amount, named = result
                recovered = k, amount
                if not named:
                    audit.setdefault("wrapped_amount", []).append(k)
        if given and not k:
            recovered = retry_result(im, i, None, read, audit)
            if recovered:
                k = recovered[0]
        card = dict(id=k, price=cost, given=bool(given))
        if named:
            card["namedCategories"] = named
        if given and k and CARDS[k]["f"] == 8:
            if not recovered and i+1 in audit.get("amount_continuation", ()):
                card.update(amount=None,amountStatus="pending")
                offers.append(card)
                continue
            card["amount"] = recovered[1] if recovered else read_amount(
                im, i, t, k, top, lower, read, facts, audit)
            if k in (8401,8402) and card["amount"] not in PRICES:
                card["amount"] = None
            if phase == "pub" and 8500 <= k < 8600 and card["amount"] is None and k not in facts:
                card["amount"] = retry_public_mean(im, k, read, audit)
            elif card["amount"] is None and k not in facts:
                recovered = retry_result(im, i, k, read, audit)
                if recovered:
                    card["amount"] = recovered[1]
            card["amountStatus"] = "read" if card["amount"] is not None else "pending"
        offers.append(card)

    retry_lot = (phase == "lot" and not any(given_flags)
                 and all(c["price"] for c in offers))
    if (check_buy or retry_lot) and sum(not c["id"] for c in offers)==1:
        missing=next(i for i,c in enumerate(offers) if not c["id"])
        card_id=retry_private_title(im,missing,read)
        if card_id and all(c["id"]!=card_id for c in offers):
            offers[missing]["id"]=card_id
            audit["lot_title_retry" if retry_lot else "private_title_retry"]=missing+1
    title = skill(skill_word[0]) if skill_word[1] >= 0.6 else None
    # The tiny zero next to the coin reads as punctuation. Require the
    # independent 免费 button in each available slot, never a missing price.
    opening = check_buy and bought[1] >= .85 and re.fullmatch(r"本轮已购0/3", bought[0])
    if (phase == "buy" and ((hero or title) == 7 or (not hero and not title and opening)) and price_slots
            and all(offers[i]["price"] is None for i in price_slots)):
        labels = read(im, [(727,174+96*i,772,195+96*i) for i in price_slots])
        if all(s.strip() == "免费" and q >= .75 for s, q in labels):
            for i in price_slots:
                offers[i]["price"] = 0
            if not hero:title = 7
            audit["freeSlots"] = [i+1 for i in price_slots]
    return Menu(offers, paid_word, bought, title, [top[1] for top in tops])


def _gift_known_categories(im, heads, read, audit=None):
    """Resolve the message naming the categories after a reveal.

    A game answer can name the categories rather than repeat the original
    question. Require two complete agreeing lists and a separate line that
    identifies this specific type of observation. Grid IDs are still read
    independently, never created from this text.
    """
    from game_rules import CATS

    extra, lower, other = read(im, [(599, 127, 810, 144), (599, 139, 700, 158),
                                   (599, 140, 703, 158)])
    phrase = "品质与品类信息"
    seen = []
    complete = 0
    for s, confidence in (*heads, extra):
        text = norm(s)
        if confidence < .8:
            continue
        if "?" in text:
            return
        m = re.fullmatch(r"已揭示(.+)品类下全部.品的(.*)", text)
        if not m:
            continue
        names = tuple(c for c in CATS if c in m[1])
        if len(names) not in (1, 2) or sum(map(len, names)) != len(m[1]):
            return
        seen.append(names)
        # The short crop may lose the last glyph of the first line.
        # Require two independently complete readings of the same phrase.
        if not phrase.startswith(m[2]):
            return
        if all(q >= .8 and norm(line) and "?" not in norm(line)
               and _quality_suffix(m[2] + norm(line), phrase) for line,q in (lower, other)):
            complete += 1
    if complete < 2 or len(set(seen)) != 1:
        return
    if audit is not None:
        audit["namedCategories"] = seen[0]
    return 5000 + len(seen[0]), None


def _quality_suffix(text, phrase):
    # One blurred glyph in the fixed wording, never in the category name.
    return (text.startswith("品质与品") and len(text) == len(phrase)
            and sum(a != b for a,b in zip(text, phrase)) <= 1)


def _gift_retry_random(im, words, read):
    """Retry clipped random visual labels without averaging disagreeing OCR."""
    heads = words[::2]
    if not all(norm(s).startswith("随机显示") for s, _ in heads):
        return
    ids = []
    retry = read(im, [(599, 127, 810, 144), (600, 127, 809, 145)])
    for text, quality in (*heads, *retry):
        label = norm(text)
        if quality < .80:
            continue
        m = re.match(r"随机显示([1-6])件", label)
        k = match(label)
        if not m or "?" in label or not k or not 2001 <= k <= 2706 or k % 100 != int(m[1]):
            return
        ids.append(k)
    if len(ids) >= 2 and len(set(ids)) == 1:
        return ids[0], None


def _gift_amount_retry(im, words, read):
    """The narrow crop can stop at the last thousands group of a long total."""
    (full, q), (lower, _), (prefix, p), (other, _) = words
    if min(q, p) < .8 or norm(lower) or norm(other):
        return
    line, part = norm(full), norm(prefix)
    if ("?" in line or not full.strip().endswith("。") or prefix.strip().endswith(("。", "."))
            or not line.startswith(part) or not re.search(r"为\d+$", part)):
        return
    k = match(line)
    if k not in CARDS or CARDS[k]["f"] != 8 or k != match(part):
        return
    value = answer_from_lines(full, "", k)
    if value is None:
        return
    # Do not splice, repair or extrapolate the clipped digits. A complete
    # question and answer must agree in both wider confirmation crops.
    check = read(im, [(599, 127, 810, 144), (599, 128, 809, 145)])
    if len(check) != 2:
        return
    for text, confidence in check:
        if (confidence < .8 or not text.strip().endswith("。") or norm(text) != line
                or answer_from_lines(text, "", k) != value):
            return
    return k, value


def gift_cyan(im):
    from scan import cv
    blue, green, red = cv.split(im[114:127, 618:709])
    return int(((blue > 125) & (green > 130) & (red < 95)).sum())


def _category_mean(heads, im, read):
    """Two complete readings. Never fill a truncated price from the catalogue."""
    from game_rules import CATS
    from unicodedata import normalize

    def question(text):
        label = norm(text)
        for i, name in enumerate(CATS):
            aliases = (name, "服饰日用") if i == 5 else (name,)
            if any(re.fullmatch(alias + r"类?藏品的平均单件价值为[0-9]*", label)
                   for alias in aliases):
                return 8509 + i

    keys = {question(s) for s,q in heads if q >= .8}
    if len(keys) != 1 or None in keys or any("?" in norm(s) for s,_ in heads):
        return
    key = keys.pop()
    full = read(im, [(598,127,825,144), (599,128,831,144)])
    if len(full)!=2 or any(q < .82 or question(s)!=key for s,q in full):
        return
    def clean(text):
        return re.sub(r",+$", ",", re.sub(r"\s+", "", normalize("NFKC",text)))
    # A '.' at the right edge can be the *decimal* point of a
    # wrapped amount. Read the lower line before accepting a short value.
    high = [clean(s) for s,_ in full]
    # Reject disagreement on any digit, including a high-confidence prefix
    # in the narrow crop. A full stop and decimal can share the same pixels.
    if len({v.rstrip("。.") for v in high})!=1:
        return
    top = high[0].rstrip("。.")
    for i,(text,q) in enumerate(heads):
        prefix = clean(text).rstrip("。.")
        # The narrow crop can end halfway through the last digit, e.g.
        # "20,53(". Only discard that clipped edge after two identical
        # full readings. Every legible digit still has to agree.
        if i and prefix.endswith("(") and len(top)>len(prefix)-1:
            prefix = prefix[:-1]
        if q>=.8 and not top.startswith(prefix):
            return
    tails = read(im, [(598,140,680,157),(599,141,688,158),
                      (599,140,659,157),(600,141,652,158)])
    if any("?" in norm(s) for s,q in tails if q>=.8):
        return
    digits = [clean(s) for s,q in tails if q>=.80 and re.search(r"\d",s)]
    if not digits:
        # Two decimals are the full precision even if the terminal punctuation
        # wrapped onto a line of its own. Do not accept an unfinished integer.
        if all(s.endswith("。") for s in high) or re.search(r"\.\d{2}$",top):
            value = answer_from_lines(top, "", key)
            if value is not None and value >= 300:
                return key,value
        return
    decimal = any(s.endswith(".") or s.endswith(".。") for s in high)
    answers = []
    for lower in digits:
        if decimal and re.fullmatch(r"\d{2}[。,\.]",lower):
            line = top + "." + lower[:2]
        elif not decimal and re.fullmatch(r"[0-9.,]+[。.]",lower):
            line = top + lower
        else:
            continue
        value = answer_from_lines(line, "", key)
        if value is not None and value >= 300:
            answers.append(value)
    if len(answers)>=2 and len(set(answers))==1:
        return key,answers[0]


def rush_gift(im, read, audit=None):
    """Private interstitial, one row below the ordinary card. No auction action."""
    from scan import cv
    cyan = gift_cyan(im)
    if audit is not None:
        audit.update(cyan=cyan,status="no_title")
    if cyan < 180:
        return None
    title, score = read(im, [(610, 110, 720, 130)])[0]
    if score < .80 or norm(title) != "抢拍获赠私密线索":
        # Keep the wording exact. A rival's "仅抢拍者可查看" is also cyan.
        if "仅抢拍者" in norm(title) or "可查看" in norm(title):
            return None
        # Cyan lettering retains contrast in blue on compressed streams.
        # Use a small local image with dedicated cache coordinates.
        mono = cv.cvtColor(im[110:130, 610:720, 0], cv.COLOR_GRAY2BGR)
        retry = read(mono, [(9, 0, 97, 19), (9, 3, 97, 18), (0, 3, 110, 18)])
        if not any(q >= .80 and norm(s) == "抢拍获赠私密线索" for s, q in retry):
            return None
    if audit is not None:
        audit["status"]="unread_answer"
    words = read(im, [(600, 128, 801, 144), (600, 140, 658, 156),
                      (599, 127, 780, 144), (600, 140, 646, 156)])
    heads = words[::2]
    if any("平均单件价值为" in norm(s) for s,_ in heads):
        recovered = _category_mean(heads, im, read)
        if recovered:
            if audit is not None:
                audit["route"]="category_mean"
            return recovered
        # Never let the generic parser turn a disputed decimal into an integer.
        if any(q >= .8 and "藏品的平均单件价值为" in norm(s)
               and match(norm(s)) in range(8509, 8515) for s,q in heads):
            return None
    if heads[0][0].strip().endswith("。") and not heads[1][0].strip().endswith(("。", ".")):
        confirmed = _gift_amount_retry(im, words, read)
        if confirmed:
            return confirmed
    if any(norm(s).startswith("已揭示") for s, _ in heads):
        return _gift_known_categories(im, heads, read, audit)
    if any(q < .80 for _, q in heads) and all(norm(s).startswith("随机显示") for s, _ in heads):
        return _gift_retry_random(im, words, read)
    # Short outline labels can be followed by unrelated overlaid text.
    if all(norm(words[i][0]).startswith("显示所有") for i in (0, 2)):
        short = read(im, [(600, 127, 727, 144), (600, 128, 730, 144)])
        ids = [match(norm(s)) for s, q in short if q >= .8 and re.fullmatch(
            r"显示所有[CBASZ]级藏品的轮.", norm(s))]
        if len(ids) == 2 and ids[0] == ids[1] and ids[0] in range(3001, 3006):
            return ids[0], None
    # A size mean can wrap before the entire answer, including 为.
    # Never concatenate a second price to an already complete first row.
    suffix = ("平均单件价值", "平均单件价", "平均单件")
    if all(norm(s).endswith(suffix) for s, _ in heads):
        # The narrow confirmation crop can stop at 单件. Require two
        # matching size questions before reading a wider number line.
        if any(norm(s).endswith("平均单件") for s, _ in heads):
            keys = [match(norm(s)) for s, _ in heads]
            if keys[0] not in (8515, 8516, 8518, 8519) or keys[0] != keys[1]:
                return None
        lower = read(im, [(599, 139, 700, 158), (598, 141, 705, 157)])
        if not all(norm(s).startswith("为") for s, _ in lower):
            return None
        words = [words[0], lower[0], words[2], lower[1]]
    answers = []
    for (head, h), (tail, t) in zip(words[::2], words[1::2]):
        k = match(norm(head)) if h >= .8 else None
        if not k or "?" in norm(head):
            return None
        amount = None
        if CARDS[k]["f"] == 8:
            if not head.strip().endswith(("。", ".")):
                if t < .75 or not tail.strip().endswith(("。", ".")):
                    return None
            else:
                tail = ""
            amount = answer_from_lines(head, tail, k)
            if amount is None:
                return None
        answers.append((k, amount))
    return answers[0] if answers[0] == answers[1] else None

# Private cards use the three auction slots. Verify the private header
# independently on each before reading its answer, even when slot one fails.
GIFT_OFFSETS = (96, 193)


def stacked_gifts(im, read, probe):
    results = []
    rows = []
    for offset in GIFT_OFFSETS:
        card = im[offset:]
        if gift_cyan(card) < 180:
            continue

        def shifted(image, boxes):
            if image is not card:  # title contrast retry on a local crop
                return read(image, boxes)
            return read(im, [(x,y+offset,right,bottom+offset)
                             for x,y,right,bottom in boxes])

        audit = dict(offset=offset)
        entry = rush_gift(card, shifted, audit)
        if entry:
            results.append(entry)
            audit.update(status="candidate",card=entry[0])
        rows.append(audit)
    if rows:
        probe["slots"] = rows
    return results


def extra_gifts(im, read):
    """Only after private ownership was established. Follow ink below
    the main answer, allowing wrapped values but never joining clues."""
    import numpy as np
    # Same text column as rush_gift. Stop at a blank line or oversized
    # graphic rather than interpreting a card elsewhere in the sidebar.
    ink = im[143:240, 598:809].min(axis=2)
    rows = (ink > 146).sum(axis=1) >= 3
    edges = np.flatnonzero(np.diff(np.r_[False, rows, False])).reshape(-1, 2)
    lines = []
    end = 143
    for a, b in edges + 143:
        if a-end > 22 or b-a > 17:
            break
        if b-a < 6:
            continue
        end = b
        if a > 143 and b < 240:
            lines.append(int((a+b)//2))
        if len(lines) == 5:
            break
    if not lines:
        return []
    boxes = [(598,y-8,810,y+9) for y in lines]
    words = read(im, boxes+[(601,y-9,808,y+8) for y in lines])
    results = []
    for side in (words[:len(lines)], words[len(lines):]):
        parsed = {}
        for j, (text, score) in enumerate(side):
            if score < .84 or "?" in norm(text):
                continue
            k = match(norm(text))
            if not k:
                continue
            if not text.strip().endswith("。"):
                if j+1 == len(side) or lines[j+1]-lines[j] > 18:
                    continue
                tail, confidence = side[j+1]
                if (confidence < .84 or match(norm(tail))
                        or not tail.strip().endswith("。")):
                    continue
                text += tail
            answer = identify(text)
            if answer and answer[0] == k:
                parsed[j] = answer
        results.append(parsed)
    return [v for j,v in results[0].items() if results[1].get(j)==v]
