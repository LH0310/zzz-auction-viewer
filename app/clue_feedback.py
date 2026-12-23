"""Describe only accepted evidence and the posterior actually displayed."""

from game_rules import CARDS, CATS, GRADES, txt, reveal_fields
from group_reveals import group_presence
from profile_mode import ART
from receipts import LABEL
from valuation.service import represented


def outline_detail(entry):
    count = len(entry.get("pictureMarks") or entry.get("marks") or ())
    return (f"新增轮廓 {count} 件" if count else "未确认新增轮廓") + " · 默认版不按图标锁价"


def missing_outline(card, tiles, facts, closed):
    """Whole-grade and whole-category cards never prove zero by absence alone."""
    number = card["args"][1]
    if card["f"] == 3:
        axis, field, target = 2, "q", GRADES[number - 1]
    else:
        axis, field, target = 3, "c", CATS[number - 1]
    if any(t.get(field) == target for t in tiles):
        return None
    present = group_presence(facts, axis, number)
    if present is False or (present is None and field == "q" and target in closed):
        label = target + " 级" if field == "q" else target
        return "已知信息", f"{label} 0 件"
    return "未读到对应轮廓", "按已有线索估值"


def money(n):
    if abs(n) < 10000:
        return f"{n:,}"
    return f"{n / 10000:.2f}万"


def change(before, after):
    if not before or not after:
        return {}
    delta = after[2] - before[2]
    narrowed = (before[3] - before[0]) - (after[3] - after[0])
    return {
        "before": list(before),
        "after": list(after),
        "delta": delta,
        "narrowed": narrowed,
    }


def difference(z):
    if "delta" not in z:
        return ""
    d = z["delta"]
    return "中位不变" if not d else "中位" + ("+" if d > 0 else "−") + money(abs(d))


def quality(entry, post, facts, reader=None):
    k = entry["id"]
    if "amount" not in entry:
        return "等数值", False
    if not represented(k, post.get("seen", ()), reader) or facts.get(k) != entry["amount"]:
        return "待计入", False
    if k in post.get("approxCategory", ()) or k in post.get("coarse", ()):
        return "近似计入", True
    return "已计入", True


def present(item, tiles):
    def covers(t):
        return 0 <= item["x"] - t["x"] < (t.get("w") or 1) and 0 <= item["y"] - t["y"] < (
            t.get("h") or 1
        )

    return any(
        covers(t) and all(t.get(k) == item[k] for k in ("q", "c", "w", "h", "itemId") if k in item)
        for t in tiles
    )


def tile_label(item):
    label = f"第{item['y'] + 1}行{item['x'] + 1}列"
    if item.get("q"):
        label += " " + item["q"]
    if item.get("c"):
        label += " " + item["c"]
    if item.get("w") and item.get("h") and not item.get("dashed"):
        label += f" {item['w']}×{item['h']}"
    elif not item.get("region"):
        label += " · 虚线，尺寸未知"
    return label


class Feedback:
    def __init__(self):
        self.last = None
        self.closed = ""
        self.rows = {}
        self.baselines = {}
        self.visual = {}
        self.signature = {}

    def observe(self, reader, view, format_value):
        if not reader.room or reader.phase not in (*LABEL, "bid"):
            return
        p = reader.p or {}
        q = view.get("q")
        clean = bool(
            q
            and not reader.issue
            and not view.get("subsetNote")
            and not reader.audit.get("unstable_grid")
            and not reader.grid_disputed
        )
        trusted = clean and p.get("q") == q
        # A pooled price can differ from the first pass. Describing a missing
        # outline needs a current board, but never attributes a price change.
        priced = clean and (trusted or (reader.box or {}).get("q") == q)
        rd = reader.audit.get("round") or reader.lastRound
        closed = view.get("closed", "")
        updates = []
        if trusted and closed and closed != self.closed:
            self.closed = closed
            key = ("skill", rd, closed)
            title = "/".join(closed) + " 轮廓"
            self.rows[key] = dict(
                source="技能",
                round=rd,
                label=title,
                status="已计入",
                applied=True,
                **change(self.last, q),
            )
            updates.append(key)
        for key, e in reader.book.entries.items():
            phase, r, k = key
            if k not in CARDS:
                continue
            old = self.rows.get(key)
            if old is None:
                self.baselines[key] = self.last
            card = CARDS[k]
            amount = e.get("amount")
            visual = card["f"] != 8
            detail = ""
            pending = False
            matches = []
            absent = None
            if visual:
                reveal = view.get("reveal") or {}
                if (
                    priced
                    and reveal.get("id") == k
                    and phase == reader.phase
                    and r == rd
                    and reveal.get("items")
                ):
                    self.visual[key] = [dict(t) for t in reveal["items"]]
                items = e.get("marks") or self.visual.get(key, [])
                names = e.get("namedCategories")
                if k == 5004 and e.get("pictureCategory"):
                    # Match the entire certified category, including prior
                    # outlines whose icon or category resolved on a later frame.
                    names = (e["pictureCategory"],)
                if names:
                    items = [t for t in reader.tiles if t.get("c") in names]
                if priced:
                    matches = [tile_label(t) for t in items if present(t, reader.tiles)]
                pictures = e.get("pictureMarks")
                if pictures and priced:
                    items = [t for t in reader.tiles if any(
                        all(t.get(f)==m[f] for f in ("x","y","w","h","q")) for m in pictures)]
                    matches = [tile_label(t) for t in items]
                count = len(matches)
                target = (
                    card["args"][1] if card["f"] == 2 else 1 if card["f"] in (14, 15, 16) else None
                )
                shown = max(len(items), e.get("count", 0))
                detail = f"{count if count else shown}" + (f"/{target}" if target else "") + " 件"
                applied = bool(count)
                pending = bool(applied and target and count < target)
                if names:
                    complete = set(names).issubset(p.get("completeCategories", ()))
                    pending = applied and not complete
                    detail = "、".join(names) + " · " + detail
                    if pending:
                        detail += " · 全品类待核"
                if k == 5004 and names and priced:
                    from item_fingerprint import NAMES
                    named = sum("itemId" in t for t in items)
                    matches = [tile_label(t) + (" "+NAMES[t["itemId"]] if "itemId" in t else "")
                               for t in items]
                    detail += f" · 图鉴 {named}/{count}"
                    pending |= bool(count and named < count)
                status = "部分计入" if pending else "已计入" if applied else "待核格盘"
                if (priced and not shown and card["f"] in (3, 7)
                        and not reader.audit.get("picker_open") and not reader.audit.get("value_conflict")):
                    absent = missing_outline(card, reader.tiles, reader.facts, closed)
                    if (absent and reader.audit.get("outline_pending")==k
                            and absent[0]=="未读到对应轮廓"):
                        absent=("待核格盘", "正在确认轮廓")
                    if absent:
                        status, detail = absent
                        if (phase, r, k) == (reader.phase, rd, reader.clue) and view.get("mode") == "read":
                            view["reason"] = status + " · " + detail
                if trusted and not ART and "p" in reveal_fields(k):
                    detail = outline_detail({"marks": matches})
                    status = "部分计入" if applied else "未确认新增"
                    pending = applied
                elif pictures and priced and ART:
                    from item_fingerprint import NAMES
                    named = sum("itemId" in t for t in items)
                    matches = [tile_label(t) + (" "+NAMES[t["itemId"]] if "itemId" in t else "")
                               for t in items]
                    detail = f"轮廓 {count}/{target} · 物品 {named}/{target}"
                    pending = bool(count and named < target)
                    status = "部分计入" if pending else "已计入" if count else "待核格盘"
            else:
                status, applied = quality(e, p, reader.facts, reader)
                if k in getattr(reader,"duplicates",()) and amount == reader.facts.get(k):
                    status, applied = "已知信息", False
                if amount is not None:
                    detail = format_value(k, amount)
                if trusted and applied and k in p.get("meanProof", {}):
                    n, total = p["meanProof"][k]
                    matches = [f"按图鉴核对 · 可行样本均为 {n} 件，合计 {total:,} 币"]
            if not trusted and not (visual and priced) and not absent:
                if old:
                    continue
                status, applied = "待核对", False
            signature = (status, detail, applied, tuple(matches))
            if signature == self.signature.get(key):
                continue
            self.signature[key] = signature
            row = {
                "source": LABEL[phase],
                "round": r,
                "label": txt(k),
                "id": k,
                "detail": detail,
                "status": status,
                "applied": applied,
                "partial": pending,
                "matches": matches,
            }
            if applied and trusted:
                row.update(change(self.baselines[key], q))
            self.rows[key] = row
            updates.append(key)
        if len(updates) > 1:
            for key in updates:
                self.rows[key]["combined"] = True
        if updates:
            for key in updates:
                self.rows[key] = self.rows.pop(key)
        # The first visual frame may already have changed the estimate
        # before the second frame confirms which card was acquired.
        reveal = view.get("reveal") or {}
        unconfirmed = (
            reveal.get("items") and (reader.phase, rd, reveal.get("id")) not in reader.book.entries
        )
        if trusted and not unconfirmed:
            self.last = tuple(q)
        if not self.rows:
            return
        # The ledger is an immutable log snapshot, never another source of facts.
        view["clueLog"] = [dict(v) for v in self.rows.values()]
        last = view["clueLog"][-1]
        text = last["status"] + " · " + last["label"]
        detail = last.get("detail")
        if detail:
            text += " " + detail
        if "delta" in last:
            text += " · " + ("合计" if last.get("combined") else "") + difference(last)
        view["clueUpdate"] = dict(last, text=text, fresh=trusted, changed=bool(updates))
