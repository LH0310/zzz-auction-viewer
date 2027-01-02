"""Shared venue rules and catalogue. No CV, UI or policy imports."""

from dataclasses import dataclass
from pathlib import Path
import json

P = Path(__file__).resolve().parent
# Earliest dated observations exhibiting the updated distribution. An
# operational exclusion boundary, not a claim about the time of a patch.
CURRENT_FROM = "20261206"


def current_match(record):
    key = str(record.get("id") or "")
    if len(key) < 9 or key[8] != "-" or not key[:8].isdigit() or key[:8] < CURRENT_FROM:
        return False
    stamp = record.get("date")
    return not stamp or str(stamp)[:10].replace("-", "") == key[:8]

DB = json.loads((P / "facts.json").read_text(encoding="utf8"))
CARDS = {c["id"]: c for c in DB["clues"]}
ROLES = {r["skill"]: r for r in DB["roles"]}
ITEMS = DB["items"]
GRADES = "CBASZ"
# s: outline, q: quality, c: category, p: picture. A point observation
# gives the top left, never the size of the item. Keep pricing and CV in sync.
REVEAL_FIELDS = {1: "s", 2: "q", 3: "qs", 4: "qscp", 5: "c", 6: "sc", 7: "qsc", 8: "qc"}


def grade_signals(facts, i):
    """Area, count, subtotal and mean all establish presence or absence."""
    return [facts[k] for k in (8101+i, 8202+i, 8301+i, 8500+i) if k in facts]


def proven_highest(facts, tiles):
    """Require observed presence and exclude every higher grade, independent of samples."""
    if 8001 in facts:
        return facts[8001]
    visible = {t.get("q") for t in tiles}
    for i in reversed(range(len(GRADES))):
        grade = GRADES[i]
        values = grade_signals(facts, i)
        if grade in visible or any(v > 0 for v in values):
            return grade
        if not values:
            return None


def reveal_fields(key):
    card = CARDS.get(key)
    if not card or card["f"] == 8:
        return ""
    return REVEAL_FIELDS.get(card["args"][0], "")


CATS = ["战术装备", "工业物资", "珠宝饰品", "音像文件", "收藏纪念", "日用服饰"]


def clue_member(axis, number, item):
    """Shared scope for catalogue checks and numeric valuation constraints."""
    g, c, w, h, _ = item
    return (axis == 1 or (axis == 2 and g == GRADES[number - 1])
            or (axis == 3 and c == CATS[number - 1])
            or (axis == 5 and w*h == number))


@dataclass(frozen=True)
class AuctionRules:
    name: str
    buy_price: int
    start: int
    increment: int
    rush_second: int
    rush_third: int
    entry: int = 0
    max_bid: int = 9000000
    max_spent: int = 300000

    def minimum(self, top):
        return top + self.increment if top else self.start

    def legal_price(self, price):
        return price is not None and (
            price == 0 or self.start <= price <= self.max_bid and (price - self.start) % self.increment == 0
        )


# OCR acceptance bounds are distinct from observed game costs.
MAX_SPENT_READING = 300000
MAX_BID_READING = 9000000
MAX_RUSH_READING = 100000
MAX_CARD_READING = 999_900  # Six-digit lot price, in hundreds.
PUBLIC = AuctionRules("大众场", 1000, 80000, 20000, 30000, 20000)
START, STEP = PUBLIC.start, PUBLIC.increment
NEWCOMER_RULES = AuctionRules("新贵场", 3000, 250000, 250000, 150000, 100000, 50000)
# The wealthy price field holds eight digits. Historical closes are not a
# game limit. Keep the offset lattice and the input width as separate checks.
WEALTHY = AuctionRules("富豪场", 6000, 600000, 500000, 300000, 200000, 100000, 99_999_999, 600000)
VENUES = {r.name: r for r in (PUBLIC, NEWCOMER_RULES, WEALTHY)}
BY_BUY = {r.buy_price: r for r in VENUES.values()}
BY_STEP = {r.increment: r for r in VENUES.values()}


def recorded_venue(game):
    """An explicit null or inconsistent venue is never a training example."""
    stock = (game.get("stock") or {}).get("room")
    if "venue" in game:
        room = game["venue"]
        if room not in VENUES or (stock and stock != room):
            return None
        return room
    # Only the public room was enabled before the venue field was added.
    # Historical stock collections from other rooms are not bidding histories.
    if stock and stock != PUBLIC.name:
        return None
    version = str(game.get("version") or "").split(".")[0].lstrip("v")
    if version and (not version.isdigit() or int(version) >= 38):
        return None
    return PUBLIC.name


def rules_for(post):
    room = post.get("room", getattr(post.get("source"), "room", PUBLIC.name))
    rules = VENUES[room]
    market = post.get("opponents")
    if (
        getattr(post.get("source"), "room", room) != room
        or getattr(market, "rules", PUBLIC) != rules
    ):
        raise ValueError("场次与报价模型不符，已暂停建议")
    return rules


def coins(v):
    return f"{v / 10000:g} 万" if v >= 10000 and v % 1000 == 0 else f"{int(v):,} 币"


def txt(c):
    return CARDS[c]["label"] if c else "未识别"
