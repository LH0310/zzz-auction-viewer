"""Parse the visible rush fee only if both crops and the button agree."""

import re

from game_rules import MAX_RUSH_READING


def observe_fee(words, bright, money, maximum=MAX_RUSH_READING):
    a, b, title, wallet = words
    fee = money(a)
    if (
        not bright
        or title[1] < 0.78
        or "提前竞拍" not in title[0].replace(" ", "")
        or not fee
        or fee != money(b)
        or min(a[1], b[1]) < 0.78
        or fee % 1000
        or not 1000 <= fee <= maximum
    ):
        return None
    # The wallet can grow beyond eight digits. Keep prices, bids and fees
    # on their existing parser and bounds. Never accept a wallet suffix.
    cash = None
    if wallet[1] >= 0.80:
        raw = wallet[0].strip().replace("，", ",").replace(".", ",")
        if re.fullmatch(r"[1-9][0-9]{2,9}|[1-9][0-9]{0,2}(?:,[0-9]{3})+", raw):
            digits = raw.replace(",", "")
            if len(digits) <= 10:
                cash = int(digits)
    return (fee, cash)
