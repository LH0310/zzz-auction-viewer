"""Geometry shared by observations and catalogue sampling."""

from dataclasses import dataclass

W, H = 12, 10
FULL = (1 << (W * H)) - 1


def rect(x, y, w, h):
    if x < 0 or y < 0 or w < 1 or h < 1 or x + w > W or y + h > H:
        raise ValueError("轮廓超出格盘")
    return sum(((1 << w) - 1) << (x + W * j) for j in range(y, y + h))


def starts_at(footprint, marker):
    """Row-major masks. A rectangle may touch only its own top-left marker.

    A multi-bit intersection with the set of markers always fails.
    """
    return marker == (footprint & -footprint)


def free_mask(tiles):
    free = FULL
    for t in tiles:
        m = rect(t["x"], t["y"], t.get("w", 1), t.get("h", 1))
        if free & m != m:
            raise ValueError("轮廓相互覆盖")
        free ^= m
    return free


def sealed_rectangles(occupied):
    """Connected empty rectangles which cannot extend into the unknown suffix."""
    free = FULL ^ occupied
    left = sum(1 << i for i in range(0, W * H, W))
    right = left << (W - 1)
    while free:
        hole = free & -free
        while True:
            adjacent = (
                (hole << W)
                | (hole >> W)
                | ((hole & ~left) >> 1)
                | ((hole & ~right) << 1)
            )
            extended = hole | (free & adjacent)
            if extended == hole:
                break
            hole = extended
        free ^= hole
        if hole.bit_length() > occupied.bit_length() or hole.bit_count() == 1:
            continue
        y, x = divmod((hole & -hole).bit_length() - 1, W)
        bottom, last = divmod(hole.bit_length() - 1, W)
        w, h = last - x + 1, bottom - y + 1
        if w > 0 and w * h == hole.bit_count() and rect(x, y, w, h) == hole:
            yield (x, y, w, h), hole


def packed_prefix(occupied):
    return not (occupied & (occupied + 1))


@dataclass(frozen=True, order=True)
class Outline:
    q: str
    x: int
    y: int
    w: int
    h: int

    @property
    def mask(self):
        return rect(self.x, self.y, self.w, self.h)
