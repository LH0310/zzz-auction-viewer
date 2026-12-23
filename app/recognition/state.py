"""Latent static board. Measurements are local, not votes for an entire screenshot.

Missing fields have likelihood ratio 1. Incompatible observations compete at
one location only. Confidence is an internal observation model, not calibrated
against the probability of winning. Game rules and the catalogue still decide
which joint configurations may be committed.
"""

from collections import Counter, deque
from math import exp, log


class Observations:
    # Symmetric observation channel, an explicit prior against new readings.
    # Two independent hits (three to replace a partition). Repeated frames
    # cannot make any probability exactly one.
    LOG_LR = log(9.0)
    PRIOR = -LOG_LR
    ACCEPT = 0.89

    def __init__(self, horizon=32):
        self.frames = deque(maxlen=horizon)
        self.counts = Counter()
        self.epoch = None

    def discard(self):
        _, frame = self.frames.popleft()
        self.counts.subtract(frame)
        for k in frame:
            if not self.counts[k]:
                del self.counts[k]

    def observe(self, frame, epoch=None, now=None):
        if epoch != self.epoch or (self.frames and now is not None and now < self.frames[-1][0]):
            self.counts.clear()
            self.frames.clear()
        self.epoch = epoch
        while self.frames and (
            len(self.frames) == self.frames.maxlen
            or (now is not None and now - self.frames[0][0] > 2.4)
        ):
            self.discard()
        # Collapse duplicate detections from the same image before updating.
        tokens = frozenset(frame)
        self.frames.append((now, tokens))
        self.counts.update(tokens)

    def probability(self, token, competitors=(), revision=False):
        votes = self.counts[token] - sum(self.counts[c] for c in competitors if c != token)
        z = self.PRIOR + self.LOG_LR * (votes - int(revision))
        return 1 / (1 + exp(-max(-32, min(z, 32))))

    def supports(self, token, competitors=(), revision=False):
        return self.probability(token, competitors, revision) >= self.ACCEPT

    def categories(self):
        # A competing reading is evidence against that location, never
        # against all the other glyphs that happened to flash with it.
        for token, n in self.counts.most_common():
            pos, c = token
            if self.supports(token, (k for k in self.counts if k[0] == pos)):
                yield pos, c


class BoardState:
    """Ephemeral observations for one reveal, separate from permanent facts."""

    def __init__(self):
        from .overlays import StickerGuard, OutlinePulse
        from .reveal_guard import RevealGuard

        self.guard = RevealGuard()
        self.stickers = StickerGuard()
        self.pulse = OutlinePulse()
        self.observations = Observations()
        self.borders = Observations()
        self.glyphs = Observations(horizon=6)
        self.objects = {}
        self.footprints = {}
        self.unexplained = set()

    def constrain(self, marks, key, tracker, now, audit, closed="", pictures=()):
        """Keep what was revealed separate from the rectangle used to draw it.

        The same marker survives phase boundaries. A later real outline can
        resolve it, including a genuine one-cell item. A dark frame, missing
        glyph or change of menu cannot do so.
        """
        from game_rules import reveal_fields

        fields = reveal_fields(key)
        marker_only = fields and "s" not in fields
        dashed = getattr(marks, "dotted", ())
        solid = getattr(marks, "continuous", ())
        self.borders.observe(
            [(pos, True) for pos in dashed] + [(pos, False) for pos in solid],
            now=now,
        )
        prior = {(t["x"], t["y"]): t for t in tracker.confirmed}
        protected = {(t["x"], t["y"]) for t in pictures}
        corrections = set()
        for pos in dashed:
            old = prior.get(pos)
            if (
                old and old.get("w") == old.get("h") == 1
                and old.get("q") not in tuple(closed) and pos not in protected
                and "itemId" not in old and not old.get("region")
                and self.borders.supports((pos, True), [(pos, False)], revision=True)
            ):
                corrections.add(pos)
        tracker.revised_points = corrections
        if corrections:
            audit["revised_points"] = sorted(corrections)
        # A point-only receipt cannot add a blank single-cell rectangle.
        # Portrait graphics can resemble one for dozens of consecutive
        # frames. Repeating that same detector result is not independent
        # boundary evidence. Allow an actual solid border, an independently
        # verified picture, or any earlier confirmed footprint through.
        # Reconsider deferred cells on every scan, including later reveals.
        if marker_only or self.unexplained:
            deferred = set()
            for t in marks:
                pos = t["x"], t["y"]
                if (pos in prior or pos in protected or pos in solid or "s" in fields
                        or t.get("w") != 1 or t.get("h") != 1 or t.get("region")
                        or t.get("q") or t.get("c") or "itemId" in t):
                    self.unexplained.discard(pos)
                elif marker_only or pos in self.unexplained:
                    # A phase change alone cannot establish an outline.
                    self.unexplained.add(pos)
                    deferred.add(pos)
            if deferred:
                audit["unexplainedSingles"] = sorted(deferred)
                marks = [t for t in marks if (t["x"], t["y"]) not in deferred]
        observed = []
        for t in marks:
            if t.get("w") != 1 or t.get("h") != 1 or t.get("region") or "itemId" in t:
                continue
            pos = t["x"], t["y"]
            old = prior.get(pos)
            if pos in protected or (old and old.get("w")):
                continue
            received = marker_only and any(t.get(f) for f in fields)
            unresolved = old and not old.get("w") and pos not in solid
            if received or unresolved:
                t.pop("w")
                t.pop("h")
                observed.append(pos)
        if observed:
            audit["point_only"] = observed
        return marks

    def occlusion(self, grid, key, now, *, revealed, reliable, audit):
        # Dimming and stickers can make an observation uninformative.
        # Neither contributes a fresh hit, extends the reference lifetime,
        # or suspends independent price/fee recognition.
        if not revealed or not reliable:
            self.pulse.ref = None
        elif self.pulse.dim(grid, key, now):
            audit["outline_pulse"] = len(self.pulse.boxes)
            return True
        if self.stickers.unchanged(grid, key) and reliable:
            audit["retained_sticker"] = True
            return True
        return False

    def review_categories(self, im, receipt, base, tiles, remaining, now, read, audit, *, require_grade=False):
        """Check centres missed by the joint outline/category detector."""
        from .evidence import mask, bounds

        votes = self.glyphs
        if votes.epoch == receipt and votes.frames:
            if len(votes.frames) >= 6 or now - votes.frames[-1][0] < .12:
                return tiles

        def eligible(t):
            return (t.get("w") and t.get("h") and not any(t.get(k)
                    for k in ("c", "region", "dashed", "itemId", "picture")))

        known = {mask(t): t.get("q") for t in base if eligible(t)}
        hits = {}
        for t in tiles:
            if not eligible(t) or (require_grade and not t.get("q")):
                continue
            pos = mask(t)
            if pos not in known or known[pos] != t.get("q"):
                continue
            if any(other is not t and mask(other) & pos for other in tiles):
                continue
            cat = read(im, t)
            if cat and bounds(t.get("q"), cat, t["w"], t["h"]):
                hits[pos] = cat
        votes.observe(hits.items(), receipt, now)
        audit["category_review"] = dict(attempt=len(votes.frames), hits=len(hits), missing=remaining)
        # Never select an arbitrary subset of competing marks.
        if not hits or len(hits) > remaining:
            return tiles
        accepted = {pos: c for pos, c in votes.categories() if hits.get(pos) == c}
        if not accepted:
            return tiles
        audit["category_review"]["added"] = len(accepted)
        return [dict(t, c=accepted[mask(t)]) if mask(t) in accepted else t for t in tiles]

    def commit(self, grid, key, now, items, verified):
        if verified and items:
            self.pulse.remember(grid, key, now, items)
        else:
            self.pulse.ref = None
        self.stickers.remember(grid, verified)

    def observe(self, tiles, epoch, now):
        from .evidence import mask, stamp, bounds

        tokens = {stamp(t): t for t in tiles}
        observations = self.observations
        observations.observe(tokens, epoch, now)
        self.objects = {
            k: dict(tokens[k] if k in tokens else self.objects[k]) for k in observations.counts
        }
        self.footprints = {k: mask(t) for k, t in self.objects.items()}
        result = list(tiles)
        for k, t in self.objects.items():
            if k in tokens or not t.get("c") or t.get("region"):
                continue
            foot = self.footprints[k]
            conflicts = [
                p
                for p, u in self.objects.items()
                if self.footprints[p] & foot
                and (
                    foot != self.footprints[p]
                    or u.get("region")
                    or any(u.get(f) and t.get(f) and u[f] != t[f] for f in ("q", "c", "w", "h"))
                )
            ]
            if any(p in tokens for p in conflicts) or not observations.supports(k, conflicts):
                continue
            same = next((p for p in result if mask(p) & foot), None)
            if same is None:
                result.append(dict(t))
            elif (
                mask(same) == foot
                and not same.get("c")
                and bounds(same.get("q"), t["c"], same.get("w"), same.get("h"))
            ):
                result[result.index(same)] = dict(same, c=t["c"])
        return result


class Partition:
    """Track a candidate as separate footprint, grade and category readings.

    A proposal is published atomically to avoid declaring a skill complete
    while one of its shapes is still provisional.
    """

    def __init__(self):
        self.evidence = Observations()

    @staticmethod
    def features(t):
        from .evidence import mask

        foot = mask(t)
        if t.get("w"):
            yield (foot, "shape", bool(t.get("region")))
        for k in ("q", "c", "itemId"):
            if t.get(k) is not None:
                yield (foot, k, t[k])

    def ready(self, base, joined, changed):
        old = {p for t in base for p in self.features(t)}
        delta = {p for t in joined for p in self.features(t)} - old
        self.evidence.observe(delta)
        for token in delta:
            foot, field, _ = token
            competitors = (
                k
                for k in self.evidence.counts
                if k[1] == field and k[0] & foot and (field == "shape" or k[2] != token[2])
            )
            if not self.evidence.supports(token, competitors, any(foot & x for x in changed)):
                return False
        return True
