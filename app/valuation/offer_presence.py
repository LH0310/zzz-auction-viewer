"""Menu hints for clue purchases only."""
from game_rules import CARDS, WEALTHY


def target(card):
    spec = CARDS.get(card)
    if not spec:
        return None
    family, args = spec["f"], spec["args"]
    if family == 3:
        return 2, args[1]
    if family == 7:
        return 3, args[1]
    if family == 8 and len(args) == 3 and args[1] in (2, 3):
        return tuple(args[1:])
    return None


def observe(previous, state, phase, room):
    """Accumulate only complete, unpaid menus within one match."""
    if room != WEALTHY.name:
        return frozenset()
    if phase not in ("buy", "lot") or any(state.get(k) for k in
            ("unstable", "subsetNote", "venueConflict", "issue")):
        return previous
    offers = state.get("offers") or ()
    if (len(offers) != 3 or len({o.get("id") for o in offers}) != 3
            or any(o.get("id") not in CARDS or o.get("given") or o.get("source")
                   or o.get("price") is None for o in offers)):
        return previous
    return previous.union(t for o in offers if (t := target(o["id"])))
