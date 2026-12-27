"""Attribute extra grades to their reveal. A colour vote alone is not a clue."""
from recognition.state import Observations
from recognition.evidence import mask,stamp,bounds
from game_rules import CARDS,GRADES,reveal_fields

def shows_grade(key,grade):
    if key not in CARDS:return False
    row=CARDS[key];family=row['f']
    if family==3:return row['args'][1]==GRADES.index(grade)+1
    return "q" in reveal_fields(key)

class RevealGuard:
    def __init__(self):
        self.from_start=False
        self.window=None;self.started=0.;self.ready=False;self.portraits=0
        self.supported={};self.pending=Observations();self.disputed=set()

    def backs(self,grade,foot):
        # Lowest set bit is the top-left cell, including for a one-cell marker.
        return any(g==grade and m&foot==m and (m&-m)==(foot&-foot)
                   for g,m in self.supported)

    def entering(self,phase,r,portrait_ok,now):
        # Only the new skill transition is affected. Never delay a final bid.
        if self.window!=(phase,r):
            self.window=(phase,r);self.started=now;self.ready=False;self.portraits=0;self.pending=Observations()
        if phase!='buy' or r not in (2,3) or self.ready:return False
        # The old portrait sometimes stays visible for one capture before
        # the next skill overlay starts.
        self.portraits=self.portraits+1 if portrait_ok else 0
        if self.portraits>=2 or now-self.started>=1.8:
            self.ready=True
            return False
        return True

    def filter(self,marks,known,source,now,audit):
        kept=[];blocked=[]
        self.pending.observe((stamp(t) for t in marks if t.get("q") in ("S","Z")),self.window,now)
        self.disputed=set()
        for t in marks:
            grade=t.get('q')
            if grade not in ('S','Z'):
                kept.append(t);continue
            foot=mask(t)
            code=(grade,foot)
            backed=self.backs(grade,foot)
            glyph=bool(t.get('c') and bounds(grade,t['c'],t.get('w'),t.get('h')))
            signal=shows_grade(source,grade)
            previous=next((p for p in known if p.get('q')==grade
                           and (p['x'],p['y'])==(t['x'],t['y'])),None)
            if previous and (backed or previous.get('c')):
                kept.append(t);continue
            # The previous round may have ended before the viewer attached.
            # In that case allow consistent unknown-origin colours, but do
            # not let them override a later stable full grade reveal.
            if not signal and not glyph and self.from_start:
                blocked.append(t);continue
            k=stamp(t)
            # A mid-game attachment has no receipt. Require stronger support
            # over a time span and discount contradictory colours.
            first=next(tick for tick,row in self.pending.frames if k in row)
            competing=(p for p in self.pending.counts if p[:2]==k[:2] and p[4]!=grade)
            if not (signal or glyph) and (self.pending.probability(k,competing)<.998 or now-first<.45):
                blocked.append(t);continue
            if signal or glyph:
                self.supported[code]=source if signal else 'category'
            kept.append(t)
        for t in known:
            g=t.get('q')
            if g not in ('S','Z') or t.get('c'):continue
            if not self.backs(g,mask(t)):
                self.disputed.add((g,mask(t)))
        if blocked:audit['unverified_rare']=blocked
        return kept



class RoleEvidence:
    """Repeated portraits can repair an initial guess, never a verified skill.

    6 and 9 use the same board tracker. Other skills can permanently change
    the meaning of earlier observations, so do not silently reinterpret them.
    """
    def __init__(self):
        self.remi_votes = 0
        self.all_grades = False
        self.confirmed = None
        self.candidate = None
        self.votes = 0

    def local_portrait(self, im, portrait, audit):
        # Template 4 is shared with pale and silver hair. Only the normal
        # first seat has this crop. Never relabel the template for all seats.
        face, score, template = portrait
        if template == 4 and not face and score >= .78:
            blue, green, red = im[79:117, 48:88].mean(axis=(0,1))
            if red >= 150 and red - green >= 28 and red - blue >= 24:
                self.remi_votes += 1
                audit["pinkPortrait"] = True
                if self.remi_votes >= 3:
                    return 8
                return None
        self.remi_votes = 0
        return face if face and score > .82 else None

    def grade_frame(self, im, tiles, audit):
        """An independent cell-colour check guards against missed grade points."""
        import cv2 as cv
        import numpy as np
        from recognition.overlays import opening_badge
        if not self.all_grades or not audit.get("pinkPortrait") or not tiles:
            return
        grid = im[105:405,118:478]
        if opening_badge(grid):
            return
        cells = cv.resize(grid, (12,10), interpolation=cv.INTER_AREA)
        observed = np.ptp(cells, axis=2) >= 22
        expected = np.zeros_like(observed)
        for t in tiles:
            x,y = t["x"],t["y"]
            expected[y:y+t.get("h",1),x:x+t.get("w",1)] = True
        if np.array_equal(expected, observed):
            audit["gradeCoverage"] = True

    def resolve(self, current, detected, audit, *, history=False):
        if detected == 2 or current == 2:
            return 2
        if current not in (None, 6, 9):
            return current
        if history:
            # Two full/cropped pairs from History.observe.
            self.confirmed = detected
        elif detected in (6, 9) and detected == audit.get("skill") and not self.confirmed:
            self.confirmed = detected
        if self.confirmed:
            result = self.confirmed
        elif not current:
            result = detected
        else:
            if (detected in (6, 9) and detected != current
                    and detected == audit.get("portrait") and audit.get("portrait_score", 0) >= .90):
                self.votes = self.votes + 1 if self.candidate == detected else 1
                self.candidate = detected
            else:
                self.votes = 0
            result = detected if self.votes >= 3 else current
        if current and result != current:
            audit["roleCorrection"] = dict(previous=current, hero=result,
                source="history" if history else "skill" if self.confirmed else "portrait")
            self.votes = 0
        return result
