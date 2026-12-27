"""Associate each receipt with its original round and phase, independently of HUD timing."""
LABEL={'buy':'已购','lot':'竞得','pub':'公示','gift':'抢拍获赠'}

class Receipts:
    def __init__(self):
        self.entries={}
        self.previous={}
        self.current={}
        self.phase=None
        self.gap=False

    def observe(self,phase,r,offers):
        # During transitions the heading animates before the old cards vanish.
        # A carried numeric result can complete an earlier receipt, but cannot
        # turn a purchase into a public clue, or a public clue into a win.
        prev={'pub':'buy','lot':'pub','buy':'lot'}[phase]
        before=(prev,r-int(phase=='buy'))
        now=(phase,r)
        if self.phase!=now:
            self.phase=now;self.current={};self.gap=False
        seen={}
        for slot,c in enumerate(offers):
            k=c['id']
            if not k or not c['given']:continue
            key=(phase,r,k)
            prior=(*before,k)
            old=self.entries.get(prior)
            seen[k]=self.current.get(k,0)+1
            # Explicitly showing the same card again is possible after flipping.
            # A new lot must first show an independent offer list.
            if (old and key not in self.entries and old['slot']==slot and
                not (self.gap and seen[k]>=2 or self.previous.get((phase,r,slot))==k)):
                c['source']=prev;c['sourceRound']=before[1]
                continue
            c['source']=phase;c['sourceRound']=r
            if seen[k]>=2:
                self.entries.setdefault(key,dict(id=k,source=phase,round=r,slot=slot))
        if not seen:self.gap=True
        if phase!='pub' and len(offers)==3:
            for i,c in enumerate(offers):
                if c['id'] and not c['given'] and c.get('price') is not None:
                    self.previous[phase,r,i]=c['id']
        self.current=seen

    def active_purchase(self, offers):
        """Two receipts can stay visible in either slot order."""
        keys=[k for phase,r,k in self.entries if (phase,r)==("buy",1)]
        if not keys:
            return offers
        # During the first capture of a new purchase it has no receipt yet.
        # The previous visual clue must not reclaim the baseline afterwards.
        latest=next((c["id"] for c in offers if c.get("given") and c.get("id")
                     and c.get("source")=="buy" and c["id"] not in keys),keys[-1])
        return [c for c in offers if c.get("id")==latest or not c.get("given")]

    @staticmethod
    def complete_pictures(entry, reveal, expected):
        marks=entry.get("pictureMarks",())
        items=reveal["items"]
        if not expected or len(marks)>=expected or len(items)!=expected:
            return
        def box(t):
            return tuple(t.get(k) for k in ("x","y","w","h","q"))
        original={box(m) for m in marks}
        if (not original.issubset({box(t) for t in items})
                or any(not t.get("w") or not t.get("h") or not t.get("q")
                       or (box(t) not in original and "itemId" not in t) for t in items)):
            return
        entry["pictureMarks"]=[{k:t[k] for k in ("x","y","w","h","q")} for t in items]

    def confirm(self,source,k,v):
        phase,r=source
        entry=self.entries.setdefault((*source,k),dict(id=k,source=phase,round=r,slot=None))
        entry['amount']=v

    def labels(self,names,format_value):
        labels=[]
        for entry in self.entries.values():
            k=entry['id'];label='R'+str(entry['round'])+' '+LABEL[entry['source']]+' · '+names(k)
            if 'amount' in entry:label+=' '+format_value(k,entry['amount'])
            elif 3001<=k<=3005 and 'count' in entry:label+=' · 已读 '+str(entry['count'])+' 件'
            elif 'count' in entry:label+=' · 新增 '+str(entry['count'])+' 件'
            labels.append(label)
        return labels


class CategoryVotes:
    """For a category-only reveal, never reinterpret a flash as a split."""
    def __init__(self,base,expected):
        self.base=[dict(t) for t in base]
        self.expected=expected
        from recognition.state import Observations
        self.evidence=Observations()
        self.locked={}
        self.cells={}
        for j,t in enumerate(base):
            for y in range(t['y'],t['y']+t.get('h',1)):
                for x in range(t['x'],t['x']+t.get('w',1)):
                    self.cells[x,y]=j

    def observe(self,marks):
        from recognition.evidence import bounds
        seen={}
        for item in marks:
            cat=item.get('c')
            if not cat:continue
            pos=(item['x'],item['y'])
            j=self.cells.get(pos)
            if j is not None:
                old=self.base[j]
                if old.get('region') or old.get('c'):continue
                if not bounds(old.get('q'),cat,old.get('w'),old.get('h')):continue
                # Solid glyph fragments can be centred. Dashed clues fix the origin.
                if (not item.get('w') or item.get('dashed')) and pos!=(old['x'],old['y']):continue
                # A newly merged region spanning two distinct objects is unsafe.
                if item.get('w') and any(self.cells.get((x,y))!=j
                    for x in range(pos[0],pos[0]+item['w']) for y in range(pos[1],pos[1]+item['h'])):continue
                pos=(old['x'],old['y'])
            if pos not in seen:seen[pos]=cat
            elif seen[pos]!=cat:seen[pos]=None
        self.evidence.observe((pos,c) for pos,c in seen.items() if c)
        for pos,c in self.evidence.categories():
            if len(self.locked)>=self.expected:break
            if pos not in self.locked:self.locked[pos]=c
        merged=[dict(t) for t in self.base]
        for pos,c in self.locked.items():
            j=self.cells.get(pos)
            if j is None:merged.append(dict(x=pos[0],y=pos[1],c=c))
            else:merged[j]['c']=c
        return merged


    def confirmed_count(self, tiles):
        return sum(any(t.get('c')==cat and (t['x'],t['y'])==(x,y) for t in tiles)
                   for (x,y),cat in self.locked.items())

    def recheck(self, tiles, marks):
        # The skill may have supplied a complete outline in the meantime.
        # Attach to that outline, never replace it with the old single cell.
        from recognition.evidence import mask, bounds
        self.observe(marks)
        out=[dict(t) for t in tiles]
        count=0
        for (x,y),cat in self.locked.items():
            pos=1<<(x+12*y)
            hit=next((t for t in out if mask(t)&pos),None)
            if hit is None:
                out.append(dict(x=x,y=y,c=cat))
            elif (hit['x'],hit['y'])==(x,y) and not hit.get('c') and not hit.get('region') and bounds(
                hit.get('q'),cat,hit.get('w'),hit.get('h')):
                hit['c']=cat
            else:continue
            count+=1
        return out,count
