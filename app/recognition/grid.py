"""A grid observation pass. Uses only revealed facts and the current trackers.

The interface has no access to a posterior or decisions. The caller applies
invalidation flags before it may show a new value or price.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import cv2 as cv
import numpy as np
from game_rules import CARDS
from recognition.contours import ColourGap, geometry, Progressive
from recognition.evidence import mask as tile_mask, StableObjects
from recognition.overlays import picture_marks, Frames
from recognition.state import BoardState
from item_fingerprint import merge_art, reconcile_prior, Identity, locate, pose_shapes
from recognition.reveal_guard import RevealGuard


@dataclass(kw_only=True)
class GridScan:
    phase: str
    hero: int | None
    previous_round: int
    room: bool
    clue: int | None
    epoch: tuple
    ref: list | None
    facts: dict
    receipts: tuple
    read_board: Callable
    identity: Identity
    frames: Frames
    flashes: BoardState
    skill: Progressive
    guard: RevealGuard
    generic: StableObjects
    has_estimate: bool
    audit: dict
    cached_grid: np.ndarray | None
    current: list
    grid_disputed: bool
    issue: str | None = None
    invalidate: bool = False
    discard_advice: bool = False
    receipt_grid: list | None = None

    def measure(self, im, r, now, art):
        tracker = self.skill.objects if self.hero == 2 and r else self.generic
        received = [k for ph, rd, k in self.receipts if ph == self.phase and rd == r]
        source = self.clue or (received[-1] if received else None)
        return self.flashes.constrain(
            self.read_board(im), source, tracker, now, self.audit,
            self.skill.closed if self.hero == 2 else "", art
        )

    def observe(self, im, r, now, full_item):
        old_art = self.identity.art
        detailed = bool(self.clue and CARDS[self.clue]["args"][0] == 4)
        # Each role can receive a public full-picture reveal. Require a
        # confirmed frame AND a receipt before consulting the second atlas.
        verified = ()
        received = bool(detailed and (self.phase, r, self.clue) in self.receipts)
        # The awarded item can turn face-up only after the final auction
        # replaces the menu. Only confirmed receipts carry across this boundary.
        if self.phase=="bid" and any(ph=="lot" and rd==r and k in CARDS and CARDS[k]["args"][0]==4
                                    for ph,rd,k in self.receipts):
            received=True
        if received or 0 <= self.identity.picture_until-now <= 3.0:
            verified = self.skill.confirmed if self.hero == 2 else self.generic.confirmed
        # Recheck visible pictures across phases. A past receipt never
        # supplies an ID or location. Require the current frame to match
        # an independent, complete contour from this match. The category may still be unknown.
        retry = {}
        if (self.room and not self.grid_disputed and self.phase in ("buy","pub","lot","gift","bid")
                and any(k in CARDS and CARDS[k]["args"][0]==4 and ph in ("buy","lot","pub","gift")
                        for ph,rd,k in self.receipts)):
            known = self.skill.confirmed if self.hero==2 else self.generic.confirmed
            retry = {locate(t):(t["q"],t.get("c")) for t in known if t.get("q") in ("Z","S")
                     and not t.get("region") and not t.get("dashed")
                     and (t["q"]=="S" or (t.get("c") and min(t.get("w") or 0,t.get("h") or 0)>=2)
                          or (t.get("w"),t.get("h")) in pose_shapes())
                     and locate(t) not in self.identity.locked}
        art = self.identity.scan(im, now, verified, received=received, retry=retry) if self.room else []
        if art != old_art:
            self.cached_grid = None
        if self.phase == "bid" and (self.hero != 2 or not r):
            region = im[105:405, 118:478]
            if self.cached_grid is not None and self.has_estimate and self.generic.pending is None:
                diff = cv.absdiff(region, self.cached_grid)
                if diff.mean() < 3 and np.count_nonzero(diff > 50) < 28:
                    return
            self.cached_grid = region.copy()
        if self.hero != 2 or not r:
            try:
                seen = merge_art(self.measure(im, r, now, art), art)
                seen = self.flashes.observe(seen, (self.phase, r, self.clue), now)
                self.audit["candidate_grid"] = seen
                if art:
                    self.generic.confirmed = reconcile_prior(
                        self.generic.confirmed, [v for v in art if v in seen]
                    )
                self.current = self.generic.observe(
                    seen, reference=self.ref, full_item=full_item, revise=True
                )
                if self.generic.replaced:
                    self.audit["replaced_boundaries"] = self.generic.replaced
                if self.generic.retained:
                    self.audit["retained_boundaries"] = self.generic.retained
            except ValueError as error:
                self.audit["unstable_grid"] = str(error)
                self.current = self.generic.confirmed
                if self.phase != "pub":
                    self.issue = str(error)
                if self.phase == "bid":
                    self.cached_grid = None
            return
        if self.phase == "bid":
            # A price change alone must not invalidate Miyabi's solved layout.
            region = im[105:405, 118:478]
            if (
                self.cached_grid is not None
                and self.current
                and self.skill.closed == "CBA"[:r]
                and self.has_estimate
                and self.skill.objects.pending is None
                and not self.skill.revision
            ):
                diff = cv.absdiff(region, self.cached_grid)
                if diff.mean() < 3 and np.count_nonzero(diff > 50) < 28:
                    return
            self.cached_grid = region.copy()
        # Run the two-frame geometry check even while the prices are being verified.
        try:
            marks = self.measure(im, r, now, art)
            decoded = marks if getattr(marks, "engine", None) == "contour-v2" else ()
            if self.room:
                art = self.frames.update(im, marks, self.identity, art, now, detailed=detailed)
                if art:
                    self.audit["picture_frames"] = art
                    clean = picture_marks(marks, art, self.identity.boxes)
                    if len(clean) != len(marks):
                        self.audit["picture_fragments"] = len(marks) - len(clean)
                    marks = clean
            marks = merge_art(marks, art)
            # A small glyph in the centre of a large picture is sometimes
            # classified as a differently coloured 1x1 item. Only a verified
            # surrounding frame may replace its geometry.
            from recognition.overlays import inner_glyphs

            if art:
                marks = inner_glyphs(marks, art)
            if self.clue and CARDS[self.clue]["args"][0] == 5:
                # A category-only reveal carries no additional grade information.
                marks = [
                    {k: v for k, v in t.items() if k != "q"} if t.get("c") and not t.get("w") else t
                    for t in marks
                ]
            # Miyabi's opening skill reveals C only. A solitary unlabelled
            # out-of-grade colour without a purchase is not a revealed object.
            if (
                r == 1
                and self.phase == "buy"
                and self.audit.get("spent") == 0
                and not any(c["given"] for c in self.audit.get("offers", ()))
            ):
                marks = [
                    t
                    for t in marks
                    if not (
                        t.get("q") in ("A", "B") and not t.get("c") and t.get("w", 1) * t.get("h", 1) == 1
                    )
                ]
            self.audit["additional_marks"] = [
                t for t in marks if t.get("q") not in set("CBA"[: min(r, 3)]) or t.get("c")
            ]
            # A number cannot reveal a new S/Z location. Only received cards
            # can authorize a marker, not cards for sale.
            keys = [k for (ph, rd, k) in self.receipts if ph == self.phase and rd == r]
            source = keys[-1] if keys else None
            marks = self.guard.filter(marks, self.skill.confirmed, source, now, self.audit)
            marks = self.flashes.observe(marks, (self.phase, r, self.clue), now)
            # Preserve verified picture IDs. V2 supplies all other solid
            # outlines; the progressive scanner only fills unchecked areas.
            from recognition.contours import verified_frames

            primary = verified_frames(im, "CBA"[:r], decoded, art)
            if decoded:
                self.audit["v2_solid"] = len(primary)
            self.current = self.skill.observe(
                im,
                r,
                self.facts,
                marks,
                self.ref,
                full_item,
                disputed=self.guard.disputed,
                art=list(art) + primary,
            )
            # candidate_grid on this path describes a disputed frame.
            # Only a successful, uncached read may count as a new vote.
            self.receipt_grid = getattr(self.skill, "measured", None)
            self.grid_disputed = False
            if self.skill.recovered:
                self.audit["recovered_rare"] = self.skill.recovered
            if self.skill.deferred:
                self.audit["deferred_marks"] = self.skill.deferred
            if self.skill.replaced:
                self.audit["replaced_weak_marks"] = self.skill.replaced
            if self.skill.retained:
                self.audit["retained_during_highlight"] = self.skill.retained
        except ValueError as error:
            if isinstance(error, ColourGap):
                self.cached_grid = None
                if error.ambiguous:
                    self.audit["colour_gaps"] = error.ambiguous
                if error.seams:
                    self.audit["seam_gaps"] = error.seams
                self.audit["grade_cells"] = {g: format(v, "030x") for g, v in error.strong.items()}
                # Only a verified subset of this game's evidence may be reused.
                # Fresh prices, attempts, expenses and clues still pass through
                # their normal checks. The uncertain grade always stays open
                # unless it was already confirmed independently in this game.
                s = self.skill
                want = "CBA"[:r]
                if (
                    self.room
                    and not self.grid_disputed
                    and r
                    and 0 < self.previous_round <= r + 1
                    and want.startswith(s.closed)
                    and not s.rare_conflict
                ):
                    if self.use_readable(error, r, marks, now):
                        return
                self.audit["unstable_grid"] = str(error)
                self.issue = str(error)
                self.invalidate = True
                self.current = []
                return
            if self.skill.candidate:
                self.audit["candidate_grid"] = self.skill.candidate
            if self.skill.rare_conflict:
                self.grid_disputed = True
                self.discard_advice = True
                self.invalidate = True
                self.current = []
                self.audit["unstable_grid"] = str(error)
                self.audit["disputed_rare"] = self.skill.rare_conflict
                self.issue = str(error)
                return
            if (
                self.phase in ("buy", "lot")
                and self.skill.confirmed
                and self.skill.closed == "CBA"[:r]
                and r == self.previous_round
                and str(error) in ("一条轮廓覆盖多件藏品", "新旧轮廓尺寸冲突", "正在确认新轮廓和品类")
                and self.skill.candidate
                and not self.skill.revision
            ):
                if geometry(self.skill.saved) == geometry(self.skill.candidate):
                    self.audit["unstable_grid"] = str(error)
                    self.current = self.skill.confirmed
                    return
            if (
                self.phase == "pub"
                and self.skill.confirmed
                and self.skill.closed == "CBA"[:r]
                and r == self.previous_round
            ):
                # Public reveals don't move previously seen tiles. Keep the last
                # verified geometry for a read-only update, including new numeric facts.
                self.audit["unstable_grid"] = str(error)
                self.current = self.skill.confirmed
                return
            self.audit["unstable_grid"] = str(error)
            self.issue = str(error)
            self.invalidate = True
            self.current = []

    def use_readable(self, error, r, marks, now):
        s = self.skill
        target = "CBA"[:r]
        prefix = error.prefix(target)
        # Validate blocked panels independently. Never turn a partial B or A
        # into an assertion that all B or A slots are known.
        if s.closed and not error.agrees(s.saved, s.confirmed, s.closed, marks):
            s.prefix_vote = None
            return False
        for t in marks:
            if t.get("q") in ("S", "Z") and not any(
                v.get("q") == t["q"] and tile_mask(t) & tile_mask(v) == tile_mask(t) for v in s.confirmed
            ):
                s.prefix_vote = None
                return False
        if len(prefix) > len(s.closed):
            clean = [t for t in error.readable if t["q"] in prefix]
            old = [t for t in clean if t["q"] in s.closed]
            if geometry(old) == geometry(s.saved) and all(
                any(t["q"] == g for t in clean) or self.facts.get(8202 + k) == 0
                for k, g in enumerate(prefix)
            ):
                key = (self.epoch, prefix, geometry(clean), tuple(sorted(self.facts.items())))
                prev = s.prefix_vote
                if prev and prev[0] == key and 0 <= now - prev[1] < 1.0:
                    # Confirm using the two actual observations and the same
                    # catalogue / overlap rules as for a full frame.
                    from copy import deepcopy

                    trial = deepcopy(s)
                    for observed in (prev[2], clean):
                        try:
                            trial.observe_tiles(observed, len(prefix), self.facts, [])
                        except ValueError as exc:
                            if str(exc) != "正在确认新轮廓和品类":
                                break
                    else:
                        if trial.closed == prefix and trial.objects.pending is None:
                            trial.prefix_vote = None
                            self.skill = s = trial
                if s.closed != prefix:
                    s.prefix_vote = (key, now, clean)
            else:
                s.prefix_vote = None
        if not s.closed or not s.confirmed:
            return False
        if not error.agrees(s.saved, s.confirmed, s.closed, marks):
            return False
        self.current = list(s.confirmed)
        self.audit.update(
            unstable_grid=str(error), verified_subset=s.closed, incomplete_grades=target[len(s.closed) :]
        )
        return True
