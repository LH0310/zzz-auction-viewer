"""Live routing for an optional, last-step wealthy calibration."""

import os

from game_rules import WEALTHY

PROFILES = {
    "1/private": "open",
    "1/public": "open",
    "1/lot": "open",
    "1/won": "open",
    "2/buy": "r2",
}


def _classify(reader, closed, tiles):
    a = reader.audit
    if os.getenv("AUCTION_SCENE_TAIL", "1") == "0":
        return "", "disabled"
    phase, rd = reader.phase, reader.lastRound
    if (
        rd not in (1, 2)
        or phase not in ("buy", "pub", "lot")
        or (rd == 2 and phase != "buy")
    ):
        return "", "outside_window"
    if closed:
        return "", "closed"
    if not tiles and not reader.facts:
        return "", "no_evidence"
    if 8002 in reader.facts:
        return "", "cell_price"
    if (
        reader.issue
        or reader.grid_disputed
        or reader.collection.conflict
        or reader.final_seen
        or a.get("round", rd) != rd
        or any(
            a.get(k)
            for k in (
                "unstable_grid",
                "unverified_rare",
                "verified_subset",
                "deferred_marks",
                "skill_transition",
                "value_conflict",
                "picker_open",
            )
        )
    ):
        return "", "unverified"

    offers = a.get("offers", ())
    # An outgoing receipt may still be visible after the heading changes.
    received = (
        any(key[:2] == (phase, rd) for key in reader.book.entries)
        or any(
            c.get("given")
            and c.get("id")
            and c.get("source", phase) == phase
            and c.get("sourceRound", rd) == rd
            for c in offers
        )
        or bool(reader.clue and reader.epoch == (phase, rd))
    )
    if rd == 2:
        if (
            received
            or a.get("purchase_seen")
            or not offers
            or any(c.get("given") for c in offers)
        ):
            return "", "not_open_menu"
        return "2/buy", "eligible"
    if phase == "lot":
        return ("1/won" if received else "1/lot"), "eligible"
    if not received:
        return "", "await_reveal"
    return ("1/private" if phase == "buy" else "1/public"), "eligible"


def select(reader, closed, tiles):
    """Only the originating reader chooses the policy. Workers use that immutable request."""
    if (
        not reader.room
        or reader.venue != WEALTHY.name
        or reader.bank.room != WEALTHY.name
    ):
        return ""
    scene, reason = _classify(reader, closed, tiles)
    reader.audit["sceneTail"] = {"scene": scene, "applied": False, "reason": reason}
    return scene


def capture_live(reader, closed, tiles, covered):
    """Single evidence boundary for both desktop readers and every live solver."""
    from selection_evidence import apply_reveals
    from .service import Evidence, calibration_bias, canonical_facts, confirmed_grid

    audit = reader.audit
    bias = calibration_bias(reader.phase, reader.lastRound, reader.hero, closed,
                            reader.grid_disputed, audit, reader.bias)
    # The fast partition solver needs actual footprints for each closed
    # grade. Keep proven zeros in closed for the general placement sampler.
    empty_grades = set(closed).difference(t.get("q") for t in tiles)
    confirmed = not empty_grades and bool(reader.skill.confirmed) and confirmed_grid(
        closed, tiles, reader.grid_disputed, audit
    )
    if covered:
        reveal = Evidence.reveal_from_key(reader.key)
    else:
        reveal = apply_reveals(reader, tiles, reader.observe_selection(tiles))
    evidence = capture(reader, closed, tiles, bias, confirmed, reveal)
    audit.pop("skill_categories", None)
    audit.pop("random_grades", None)
    audit.update(evidence.reveal.fields(audit.get("complete_reveals", ())))
    audit["valuation_input"] = dict(
        closed=evidence.closed, confirmed=evidence.confirmed, scene=evidence.scene
    )
    if reader.duplicates:
        reader.duplicates = {
            k for k in reader.duplicates if k in reader.facts and
            canonical_facts({i:v for i,v in reader.facts.items() if i!=k}, tiles, closed, evidence.reveal)
            == evidence.facts
        }
        if reader.duplicates:
            audit["redundantFacts"] = sorted(reader.duplicates)
    return evidence


def capture(reader, closed, tiles, bias, confirmed, reveal):
    """A phase is a calibration opportunity only when the evidence changes."""
    from .service import Evidence
    from dataclasses import replace

    scene = select(reader, closed, tiles)
    current = Evidence.capture(closed, tiles, reader.facts, bias, confirmed=confirmed,
                               reveal=reveal, scene=scene)
    old = reader.key
    audit = reader.audit.get("sceneTail")
    if (not old or not audit or audit["reason"] in ("disabled", "unverified")
            or reader.issue or reader.grid_disputed or reader.collection.conflict
            or reader.audit.get("round", reader.lastRound) != reader.lastRound
            or any(reader.audit.get(k) for k in ("unstable_grid","unverified_rare",
                   "verified_subset","deferred_marks","skill_transition","value_conflict","picker_open"))):
        return current
    previous = Evidence.scene_from_key(old)
    if scene != previous and current.key != old:
        same = replace(current, scene=previous)
        if same.key == old:
            audit.update(scene=previous, reason="same_evidence")
            return same
    return current


def apply(bank, post, evidence, *, marginal=False):
    """Apply exactly once, after the v129 posterior or pooled price law is final."""
    scene = getattr(evidence, "scene", "")
    profile = PROFILES.get(scene)
    if not profile or not post or post.get("sceneTail"):
        return post
    if getattr(bank, "room", bank) != WEALTHY.name or evidence.closed:
        return post
    if (
        not (evidence.tiles or evidence.facts)
        or post.get("cellPrice")
        or post.get("solver") == "empirical"
    ):
        return post
    from valuation.scene_tail import condition

    return condition(bank, post, evidence, profile=profile, marginal=marginal)


def record(reader, evidence, info):
    """Log the posterior that actually supplied this frame's quantiles."""
    scene = getattr(evidence, "scene", "")
    if not scene:
        return
    selected = reader.box or reader.p or {}
    source = "pool" if reader.box else "joint"
    if selected.get("progress", {}).get("reused"):
        source = "preview"
    meta = selected.get("sceneTail")
    if meta:
        info["sceneTail"] = meta
        reason = "applied"
    elif not selected:
        reason = "no_posterior"
    elif selected.get("cellPrice") or selected.get("solver") == "empirical":
        reason = "fallback"
    else:
        reason = "model_guard"
    reader.audit["sceneTail"] = dict(
        meta or {}, scene=scene, applied=bool(meta), reason=reason, source=source
    )
