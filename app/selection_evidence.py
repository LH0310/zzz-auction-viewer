"""Evidence of how a set of visible tiles was chosen. No outcome or valuation."""

from collections import defaultdict
from typing import NamedTuple
from game_rules import CARDS, CATS, GRADES, ITEMS

_PICTURE_SHAPES = {(q,c,w,h) for q,c,w,h,_ in ITEMS}


class Reveal(NamedTuple):
    categories: tuple = ()
    random_grades: bool = False
    explicit: tuple = ()
    counts: tuple = ()
    points: tuple = ()

    @classmethod
    def recorded(cls, state):
        """Use only tags actually saved before this decision, never the receipt."""
        obs = state.get("observed") or state
        if any(state.get(k) for k in ("unstable", "subsetNote", "venueConflict")):
            return cls()
        if any(
            obs.get(k)
            for k in (
                "unstable_grid",
                "verified_subset",
                "unverified_rare",
                "deferred_marks",
            )
        ):
            return cls()
        if obs.get("picker_open") and not (
            state.get("phase") == "bid" and obs.get("confirmed_bid_overlay") is True
        ):
            return cls()
        counts = tuple(sorted((c,n) for c,n in obs.get("skill_counts",())
                              if c in CATS and isinstance(n,int) and 0<=n<=120)) if state.get("hero")==3 else ()
        names = obs.get("skill_categories")
        if isinstance(names, (list, tuple)):
            explicit = tuple(sorted({CATS[CARDS[k]["args"][1]-1]
                for k in obs.get("complete_reveals", ()) if k in range(7001, 7007)}))
            cats = tuple(sorted({c for c in names if c in CATS and
                                 (state.get("hero") == 5 or c in explicit)}))
            if cats:
                return cls(cats, False, tuple(c for c in explicit if c in cats),counts,
                           tuple(c for c in obs.get("point_categories",()) if c in explicit))
        if obs.get("random_grades") is True and random_role(
            state.get("hero"), state.get("round", state.get("rd"))
        ):
            return cls(random_grades=True)
        return cls(counts=counts)

    def fields(self, proved=()):
        fields = {}
        if self.counts:
            fields["skill_counts"] = self.counts
        if self.points:
            fields["point_categories"] = self.points
        if self.categories:
            fields["skill_categories"] = self.categories
            if self.explicit:
                fields["complete_reveals"] = sorted(set(proved).union(
                    k for k in range(7001, 7007) if CATS[CARDS[k]["args"][1]-1] in self.explicit))
            return fields
        if self.random_grades:
            return dict(random_grades=True)
        return fields


def random_role(hero, rd):
    return hero in (4, 7, 9) or (hero == 8 and rd in (1, 2, 3))


def complete_groups(tiles):
    """A point or unread colour prevents certifying the entire named group."""
    groups = defaultdict(list)
    partial = set()
    for t in tiles:
        c = t.get("c")
        if c not in CATS:
            continue
        if (
            not t.get("w")
            or not t.get("h")
            or t.get("q") not in tuple(GRADES)
            or t.get("region")
            or t.get("dashed")
        ):
            partial.add(c)
        else:
            groups[c].append((t["x"], t["y"], t["w"], t["h"], t["q"]))
    return {c: tuple(sorted(v)) for c, v in groups.items() if c not in partial}


def grade_sample(tiles):
    return bool(tiles) and all(
        t.get("q") in tuple(GRADES)
        and not t.get("c")
        and not t.get("region")
        and "itemId" not in t
        and "topCell" not in t
        for t in tiles
    )


def random_receipts(tiles, receipts):
    """Require a one-to-one count match. Extremes and skill reveals are not random."""
    if not grade_sample(tiles):
        return False
    expected = shapes = 0
    for _, _, key in receipts:
        card = CARDS.get(key)
        if not card:
            return False
        if card["f"] == 8:
            continue
        op = card["args"][0]
        if card["f"] != 2 or op not in (2, 3):
            return False
        count = card["args"][1]
        expected += count
        if op == 3:
            shapes += count
    return expected == len(tiles) and shapes == sum(
        bool(t.get("w") and t.get("h") and not t.get("dashed")) for t in tiles
    )


def _members(tiles):
    """Retain confirmed anchors and partial clues across the round boundary."""
    result = defaultdict(list)
    for t in tiles:
        if t.get("c") in CATS:
            # Unlocated markers and regions cannot certify a transition.
            if t.get("region") or t.get("x") is None or t.get("y") is None:
                result[t["c"]].append(None)
                continue
            w = t.get("w") if t.get("h") and not t.get("dashed") else None
            result[t["c"]].append((t["x"], t["y"], w, t.get("h") if w else None, t.get("q")))
    return result


def _completed(old, group):
    """Require an actual gain and a compatible, distinct match for each old item."""
    if not old or None in old or len(old) > len(group):
        return False
    used = set()
    for x, y, w, h, q in old:
        for j, (u, v, a, b, grade) in enumerate(group):
            if not (u <= x < u+a and v <= y < v+b):
                continue
            if j in used or (q and q != grade) or (w and (x,y,w,h) != (u,v,a,b)):
                return False
            used.add(j)
            break
        else:
            return False
    return len(old) < len(group) or any(not w or not q for _, _, w, _, q in old)


# These two skills have fixed scope. Other roles either reveal grades,
# choose a random category, or require an independently identified receipt.
FIXED_OUTLINES = {12: (1, ("珠宝饰品", "收藏纪念")), 3: (2, ("收藏纪念",))}


class SkillReveals:
    """Per-match evidence. Never equate a category icon with a complete reveal.

    A Ye batch can only start before a purchase in the corresponding round.
    Require two matching board reads in that window. A later change withdraws
    that category, even if the previous shape set reappears during a flash.
    """

    def __init__(self):
        self.round = 0
        self.last_read = None
        self.seen = set()
        self.previous = set()
        self.members = {}
        self.before = {}
        self.used = set()
        self.proved = {}
        self.listed = set()
        self.marker_pending = {}
        self.marker_proof = {}
        self.marker_raw = None
        self.fixed_votes = {}
        self.fixed_proof = {}
        self.fixed_role = None
        self.review = {}
        self.pending = None
        self.blocked = False

    def fixed_outlines(self, reader, tiles, raw, fresh):
        """Check role-specific outlines without depending on a history click.

        During the introductory animation even consecutive reads can miss
        items hidden under the portrait. Require a settled portrait or an
        independent history confirmation, then three full matching grids.
        """
        hero = reader.hero
        if self.fixed_role != hero:
            self.fixed_votes.clear()
            self.fixed_proof.clear()
            self.fixed_role = hero
        if hero not in FIXED_OUTLINES:
            return ()
        start, categories = FIXED_OUTLINES[hero]
        audit = reader.audit
        rd = audit.get("round") or reader.lastRound
        if not rd or rd < start:
            return ()
        face = audit.get("portrait") if (audit.get("portrait_score") or 0) >= .85 else None
        if face not in (None, 0, hero) or audit.get("skill") not in (None, 0, hero):
            self.fixed_votes.clear()
            self.fixed_proof.clear()
            return ()
        history = getattr(reader,"history",None)
        active = []
        for cat in categories:
            def shapes(rows):
                group = [t for t in rows if t.get("c")==cat]
                if not group or any(t.get("region") or t.get("dashed") or
                                    not t.get("w") or not t.get("h") for t in group):
                    return ()
                if history and cat in history.counts and len(group)!=history.counts[cat]:
                    return ()
                return tuple(sorted((t["x"],t["y"],t["w"],t["h"]) for t in group))

            group = shapes(tiles)
            if not group or group != self.fixed_proof.get(cat):
                self.fixed_proof.pop(cat,None)
            if fresh:
                ready = face == hero or (history and cat in history.outlines)
                if group and ready and group == shapes(raw):
                    last, n = self.fixed_votes.get(cat,(None,0))
                    n = n+1 if last==group else 1
                    self.fixed_votes[cat] = (group,n)
                    if n>=3:
                        self.fixed_proof[cat] = group
                else:
                    self.fixed_votes.pop(cat,None)
            if self.fixed_proof.get(cat):
                active.append(cat)
        return active

    def observe(
        self,
        hero,
        rd,
        phase,
        tiles,
        receipts=(),
        *,
        fresh=False,
        purchased=False,
        reliable=True,
        raw=None,
    ):
        if hero != 5:
            if self.round:
                self.__init__()
            # These agents do not automatically reveal graded silhouettes here.
            if reliable and random_role(hero, rd) and random_receipts(tiles, receipts):
                return Reveal(random_grades=True)
            return Reveal()
        if not reliable or not rd:
            self.review.clear()
            self.pending = None
            return Reveal()
        if rd < self.round:
            self.__init__()
        if fresh and raw is not None:
            # Polling a background worker can revisit one capture. Two
            # evaluations of the same decoded list are only one reading.
            fresh = raw is not self.last_read
            self.last_read = raw
        if rd != self.round:
            self.blocked = rd != self.round + 1
            self.round = rd
            self.previous = self.seen.copy()
            self.before, self.members = self.members, {}
            self.pending = None
        now = complete_groups(tiles)
        if fresh:
            self.members.update(_members(tiles))
        self.seen.update(t["c"] for t in tiles if t.get("c") in CATS)
        for c, group in tuple(self.proved.items()):
            if now.get(c) != group:
                del self.proved[c]
        # History names a fully revealed category, never its contents.
        # Require two new, clean observations of all its visible members.
        if self.listed and fresh and raw is not None:
            visible = complete_groups(raw)
            for cat in self.listed:
                group = now.get(cat)
                if not group or visible.get(cat) != group:
                    self.review.pop(cat, None)
                elif self.review.get(cat) == group:
                    self.proved[cat] = group
                else:
                    self.review[cat] = group
        self.used.update(self.proved)
        new = self.seen - self.previous
        # A random clue can name the category one or two rounds before Ye
        # completes it. Compare the last reliable previous-round shapes,
        # never the first transient frame from this same purchase window.
        if rd > 1 and not self.blocked and raw is not None:
            new.update(c for c, group in now.items()
                       if c not in self.used and _completed(self.before.get(c), group))
        if (
            rd > 3
            or phase != "buy"
            or purchased
            or len(new) > 1
            or any(p == "buy" and r == rd for p, r, _ in receipts)
        ):
            self.blocked = True
        if fresh and not new:
            self.pending = None
        if not self.blocked and fresh and len(new) == 1:
            cat = next(iter(new))
            group = now.get(cat)
            if not group or (
                raw is not None and complete_groups(raw).get(cat) != group
            ):
                self.pending = None
            elif self.pending == (cat, group):
                self.proved[cat] = group
                self.used.add(cat)
                self.blocked = True
            else:
                self.pending = (cat, group)
        return Reveal(tuple(sorted(self.proved)))


class CompleteReveals:
    """Certify receipt scope on two fresh reads, including already known tiles."""

    def __init__(self):
        self.pending = {}
        self.proved = {}
        self.last = None
        self.skill_grade_group = ()
        self.skill_grade_votes = 0
        self.skill_grade_raw = None

    def all_grade_count(self, reader, tiles, raw, clean):
        """Count one item per marker only after the entire skill reveal is certified."""
        audit = reader.audit
        rd = audit.get("round") or reader.lastRound
        active = reader.hero == 8 and rd == 4 and reader.role_evidence.all_grades
        if not active:
            self.skill_grade_group = ()
            self.skill_grade_votes = 0
            return
        group = self.group(1002, tiles)
        if group != self.skill_grade_group:
            self.skill_grade_group = group
            self.skill_grade_votes = 0
        if not group:
            return
        if raw is not None and raw is not self.skill_grade_raw:
            self.skill_grade_raw = raw
            seen = self.group(1002, raw)
            if clean and audit.get("gradeCoverage") and group == seen:
                self.skill_grade_votes = min(3, self.skill_grade_votes + 1)
            elif self.skill_grade_votes < 3 or (clean and set(seen) - set(group)):
                self.skill_grade_votes = 0
        if self.skill_grade_votes >= 3:
            # Retain a previously proved observation when an overlay hides
            # the same markers. A changed board must be verified from scratch.
            for i, grade in enumerate(GRADES):
                count = reader.facts.get(8202+i)
                if count is not None and count != sum(t["q"] == grade for t in tiles):
                    return
            audit["allGradeCount"] = len(group)
            return len(group)

    @staticmethod
    def group(key, tiles):
        from grid_geometry import free_mask, packed_prefix, FULL
        card = CARDS[key]
        group = tiles
        if card["f"] == 3:
            grade = GRADES[card["args"][1]-1]
            group = [t for t in tiles if t.get("q") == grade]
        elif card["f"] == 7:
            cat = CATS[card["args"][1]-1]
            group = [t for t in tiles if t.get("c") == cat]
        if not group or any(t.get("region") or t.get("dashed") for t in group):
            return ()
        if key == 1002:
            if any(t.get("q") not in tuple(GRADES) for t in group):
                return ()
        elif any(not t.get("w") or not t.get("h") for t in group):
            return ()
        try:
            free = free_mask(group)
        except ValueError:
            return ()
        if key == 1001 and not packed_prefix(FULL ^ free):
            return ()
        return tuple(sorted((t["x"], t["y"], t.get("w"), t.get("h"),
                             t.get("q") if key == 1002 else None) for t in group))

    def observe(self, entries, tiles, raw, reliable, identity=None):
        keys = {k for _, _, k in entries if k in (1001, 1002)
                or 3001 <= k <= 3005 or 7001 <= k <= 7006}
        # A random category receipt names its targets only through the
        # changes attributed to that card. Never guess from the whole board.
        for (_, _, k), entry in entries.items():
            if k in (5001, 5002, 5004):
                # The two matching OCR reads are stronger than a diff of
                # icons, which can include an old item identified late.
                if entry.get("pictureIncomplete"):
                    continue
                if "namedCategories" in entry:
                    names = set(entry["namedCategories"])
                elif k == 5004 and "pictureCategory" in entry:
                    names = {entry["pictureCategory"]}
                else:
                    names = {t.get("c") for t in entry.get("marks", ())}
                if len(names)==CARDS[k]["args"][1] and names.issubset(CATS):
                    keys.update(j for j in range(7001,7007)
                                if CATS[CARDS[j]["args"][1]-1] in names)
        if not reliable:
            self.pending.clear()
            return
        fresh = raw is not None and raw is not self.last
        if fresh:
            self.last = raw
            if keys and identity is not None and identity.locked:
                raw = identity.apply(raw)[0]
            for entry in entries.values():
                scope = entry.get("pictureScope")
                if scope and not entry.get("pictureIncomplete") and entry.get("pictureCategory") in CATS:
                    raw = [dict(t,c=entry["pictureCategory"]) if not t.get("c") and
                           tuple(t.get(k) for k in ("x","y","w","h","q")) in scope else t for t in raw]
        for k in set(self.proved) | set(self.pending) | keys:
            group = self.group(k, tiles) if k in keys else ()
            if self.proved.get(k) != group:
                self.proved.pop(k, None)
            if not group:
                self.pending.pop(k, None)
            elif fresh:
                seen = self.group(k, raw)
                if seen != group:
                    self.pending.pop(k, None)
                    if seen and set(seen) - set(group):
                        self.proved.pop(k, None)
                elif self.pending.get(k) == group:
                    self.proved[k] = group
                    self.pending.pop(k, None)
                elif k not in self.proved:
                    self.pending[k] = group

    def counts(self, verified=False):
        result = {}
        for key, group in self.proved.items():
            if key == 1002 and not verified:
                continue
            if key in (1001, 1002):
                result[8201] = len(group)
                if key == 1002:
                    for i, q in enumerate(GRADES):
                        result[8202+i] = sum(t[-1] == q for t in group)
            elif 3001 <= key <= 3005:
                result[8202+key-3001] = len(group)
        return result

    def categories(self):
        return tuple(sorted(CATS[CARDS[k]["args"][1]-1] for k in self.proved if 7001 <= k <= 7006))


def clear_inferred(reader):
    for k, source in list(getattr(reader, "received", {}).items()):
        if source[0] == "outline":
            reader.received.pop(k)
            reader.facts.pop(k, None)


def picture_scope(reader, tiles, raw, entry, clean):
    """First public picture on a previously blank board. Confirm the
    category separately from the item identity on two fresh observations."""
    name = entry.get("pictureCategory")
    if name not in CATS or reader.hero != 11:
        return
    def shape(t):
        return tuple(t.get(k) for k in ("x", "y", "w", "h", "q"))

    audit = reader.audit
    if (reader.epoch == ("pub", 1) and reader.clue == 5004 and clean
            and not reader.phase_base and tiles and raw is not None
            and all(k in CARDS and CARDS[k]["f"] == 8 for src, rd, k in reader.book.entries
                    if src == "buy" and rd == 1)):
        shapes = frozenset(map(shape, tiles))
        if not entry.get("pictureScope") or len(shapes) > len(entry["pictureScope"]):
            entry["pictureIncomplete"] = True
            entry["pictureMinimum"] = max(entry.get("pictureMinimum", 0), len(shapes))
        if (raw is not reader.complete.last and audit.get("picture_category") == name
                and (audit.get("visible_pictures") or {}).get("candidates") == len(tiles)
                and len(shapes) == len(tiles) and frozenset(map(shape, raw)) == shapes
                and all(not t.get("c") or t["c"] == name for t in tiles)
                and any(t.get("c") == name for t in tiles)
                and all((grade,name,width,height) in _PICTURE_SHAPES
                        for _,_,width,height,grade in shapes)):
            if frozenset(entry.get("pictureVote", ())) == shapes:
                entry["pictureScope"] = tuple(sorted(shapes))
            entry["pictureVote"] = tuple(sorted(shapes))
    scope = entry.get("pictureScope")
    if not scope:
        return
    matched = [t for t in tiles if shape(t) in scope]
    if (len(matched) != len(scope) or any(t.get("c") not in (None,name) for t in matched)
            or any(t.get("c") == name and shape(t) not in scope for t in tiles)):
        entry["pictureIncomplete"] = True
        return
    def tag(t):
        return dict(t,c=name) if not t.get("c") and shape(t) in scope else t
    tiles[:] = [tag(t) for t in tiles]
    entry["pictureIncomplete"] = len(scope) < entry.get("pictureMinimum", 0)
    audit["picture_scope_count"] = len(scope)


def apply_reveals(reader, tiles, reveal):
    tracker = reader.complete
    audit = reader.audit
    clean = reader.room and not reader.issue and not reader.grid_disputed and not any(
        audit.get(k) for k in ("verified_subset", "unstable_grid", "unverified_rare",
                              "deferred_marks", "picker_open", "disputed_rare"))
    raw = getattr(reader, "reveal_grid", None)
    if raw is None:
        raw = audit.get("candidate_grid")
    entries = reader.book.entries
    epoch = getattr(reader, "epoch", None)
    if (epoch and reader.clue == 5004 and (*epoch, 5004) in entries
            and audit.get("picture_category") in CATS):
        entry = entries[(*epoch, 5004)]
        name = audit["picture_category"]
        if entry.setdefault("pictureCategory", name) != name:
            entry["pictureCategory"] = None
    if ("pub", 1, 5004) in entries and reader.hero == 11:
        picture_scope(reader, tiles, raw, entries["pub", 1, 5004], clean)
    tracker.observe(entries, tiles, raw, clean, getattr(reader, "identity", None))
    skill_count = tracker.all_grade_count(reader, tiles, raw, clean)
    if clean:
        # Whole-quality points alone cannot distinguish a missed point
        # from an absent grade. Require an independent total or full geometry.
        verified = reader.facts.get(8201) == len(tiles) or 1001 in tracker.proved
        counts = tracker.counts(verified)
        if skill_count is not None:
            counts.setdefault(8201,skill_count)
        for k, source in list(reader.received.items()):
            if source[0] == "outline" and counts.get(k) != reader.facts.get(k):
                reader.received.pop(k)
                reader.facts.pop(k, None)
        for k, n in counts.items():
            if k not in reader.facts:
                reader.facts[k] = n
                reader.received[k] = ("outline", reader.lastRound)
            elif reader.facts[k] != n:
                audit["outline_conflict"] = k
    if tracker.proved:
        audit["complete_reveals"] = sorted(tracker.proved)
    else:
        audit.pop("complete_reveals", None)
    cats = set(tracker.categories())
    history = getattr(reader,"history",None)
    skills = getattr(reader,"disclosures",None)
    ellen = history and reader.hero == 3
    counts = tuple(sorted(history.counts.items())) if ellen else ()
    points = set()
    if skills and clean:
        listed = set(skills.listed)
        if history and reader.hero == 1:
            listed.update(history.graded)
        if ellen:
            listed.update(history.counts)
            listed.update(history.graded)
            listed.update(history.outlines)
        fresh = raw is not None and raw is not skills.marker_raw
        if fresh:
            skills.marker_raw = raw
        cats.update(skills.fixed_outlines(reader,tiles,raw,fresh))
        for cat in listed:
            expected = history.counts.get(cat) if ellen else None
            def signature(rows):
                group = [t for t in rows if t.get("c") == cat]
                if not group or (expected is not None and expected != len(group)):
                    return ()
                if any(t.get("region") or not (t.get("q") or
                       (t.get("w") and t.get("h") and not t.get("dashed"))) for t in group):
                    return ()
                return tuple(sorted((t["x"],t["y"],t.get("q") or "") for t in group))
            now = signature(tiles)
            if skills.marker_proof.get(cat) != now:
                skills.marker_proof.pop(cat,None)
            if fresh:
                if now and signature(raw)==now:
                    if skills.marker_pending.get(cat)==now:
                        skills.marker_proof[cat]=now
                    skills.marker_pending[cat]=now
                else:
                    skills.marker_pending.pop(cat,None)
            if now and skills.marker_proof.get(cat)==now:
                cats.add(cat)
                if any(t.get("c")==cat and (not t.get("w") or t.get("dashed")) for t in tiles):
                    points.add(cat)
    if cats:
        return Reveal(tuple(sorted(set(reveal.categories).union(cats))), False, tuple(sorted(cats)), counts, tuple(sorted(points)))
    return reveal._replace(counts=counts)
