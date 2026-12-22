"""Interpret empty grade and category reveals from the board and numeric clues."""

import cv2 as cv
import numpy as np

from game_rules import CARDS, GRADES
from recognition.contours import Progressive, geometry


def group_presence(facts, axis, number):
    """True for positive evidence, False for a proven zero, None if unknown.

    Numeric cards encode grade (2) and category (3) in their arguments.
    A count, area, subtotal or mean can establish presence independently.
    """
    values = [v for k, v in facts.items() if k in CARDS and CARDS[k]["f"] == 8
              and CARDS[k]["args"][1:3] == [axis, number]]
    if any(values):
        return True
    highest = facts.get(8001)
    if axis == 2 and highest in tuple(GRADES):
        top = GRADES.index(highest) + 1
        if number >= top:
            return number == top
    if 0 in values:
        return False
    return None


def visible_grid(grid):
    """Require the dark gutters of the 12 by 10 board in both directions."""
    # Sample nine points per cell. Even one completely blacked-out cell
    # could hide the only item of the grade being revealed.
    samples = grid[5::10, 5::10].reshape(10, 3, 12, 3, 3)
    if (samples.max(axis=(1, 3, 4)) < 12).any():
        return False
    # Sample on either side of each expected seam. A black frame or a flat
    # overlay can produce the same empty detector output as an empty board.
    for plane in (grid[:, :, 1], grid[:, :, 1].T):
        cells = plane[15::30].reshape(-1, plane.shape[1] // 30, 30)
        centers = cells[:, :, 15].astype(np.int16)
        sides = np.minimum(centers[:, :-1], centers[:, 1:])
        gutter = np.minimum(cells[:, :-1, -2:].min(2), cells[:, 1:, :3].min(2))
        if ((sides >= 12) & (sides - gutter >= 4)).mean() < .25:
            return False
    return True


def possible_grade(grid, grades, solid):
    """Weak colour can veto a zero vote, never establish an item or price."""
    # Average neighbouring pixels before testing colour. Near-black gaps
    # and neutral board texture can have high HSV saturation from noise.
    small = cv.resize(grid, (180, 150), interpolation=cv.INTER_AREA)
    hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV)
    hue, sat, val = cv.split(hsv)
    # Absolute channel spread of at least six levels, including faded
    # but bright panels. Avoid an 8-bit product overflow.
    coloured = (val >= 12) & (sat.astype(np.uint16) * val >= 6 * 255)
    for t in solid:
        # Artwork on known items cannot be a separate hidden footprint.
        x, y = t["x"] * 15, t["y"] * 15
        coloured[y:y + t["h"] * 15, x:x + t["w"] * 15] = False
    # Hue windows match recognition.contours.colours. Require coherent
    # colour within a cell, including narrow remnants of an occluded edge.
    for grade, lo, hi in (("C", 57, 88), ("B", 95, 120), ("A", 126, 151)):
        if grade not in grades:
            continue
        mask = coloured & (hue >= lo) & (hue <= hi)
        cells = mask.reshape(10, 15, 12, 15).transpose(0, 2, 1, 3)[:, :, 1:14, 1:14]
        if (cells.mean((2, 3)) > .19).any():
            return True
        # Chroma bleeding from adjacent JPEG blocks can leave a single
        # dark line. A narrow edge needs contrast with the board itself.
        edges = cells & (val.reshape(10, 15, 12, 15).transpose(0, 2, 1, 3)[:, :, 1:14, 1:14] >= 36)
        if (edges.sum(2) >= 9).any() or (edges.sum(3) >= 9).any():
            return True
    return False


class ProgressiveGrades(Progressive):
    def __init__(self):
        super().__init__()
        self.frame = self.empty_vote = None

    def begin_frame(self, epoch, now, grid):
        # Move the vote before any early returns. A picker, transition,
        # failed decoder or ambiguous colour must break the sequence.
        previous, self.empty_vote = self.empty_vote, None
        self.frame = None
        if grid is None:
            return
        # Once all grades have real footprints, a loss can only be an
        # occlusion. Leave ordinary frames on the original detection path.
        if self.closed == "CBA"[:epoch[1]] and {t["q"] for t in self.saved}.issuperset(self.closed):
            return
        if visible_grid(grid):
            self.frame = (epoch, now, previous, grid)

    def observe_tiles(self, solid, r, facts, other, *args, **kwargs):
        frame, self.frame = self.frame, None
        if frame:
            facts = self.grade_counts(frame, "CBA"[:r], solid, facts, other)
        return super().observe_tiles(solid, r, facts, other, *args, **kwargs)

    def grade_counts(self, frame, want, solid, facts, other):
        missing = set(want).difference(t["q"] for t in solid)
        if not missing or any(t.get("q") in missing for items in (other, self.confirmed) for t in items):
            return facts
        zeros = {}
        uncertain = set()
        for grade in missing:
            index = GRADES.index(grade)
            present = group_presence(facts, 2, index + 1)
            if present:
                return facts
            zeros[8202 + index] = 0
            if present is None:
                uncertain.add(grade)

        epoch, now, previous, grid = frame
        if uncertain and possible_grade(grid, uncertain, solid):
            return facts
        if uncertain.difference(self.closed):
            key = (epoch, geometry(solid), geometry(other), tuple(sorted(facts.items())))
            start, count = now, 1
            if previous and previous[0] == key and 0 < now - previous[2] <= 1.:
                start, count = previous[1], previous[3] + 1
            self.empty_vote = (key, start, now, count)
            if count < 3 or now - start < 1.:
                return facts
        # Only the contour check sees these counts. A later positive
        # silhouette can be confirmed normally, without editing receipts.
        return facts | zeros
