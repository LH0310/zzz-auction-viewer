"""Receipt validation, including a separate, explicitly partial gross-value label."""
import re,unicodedata

def parse(word,minimum=.65):
    raw,conf=word
    if conf<minimum:return
    s=re.sub(r'\s','',unicodedata.normalize('NFKC',raw)).replace('−','-').replace('.',',')
    # A group delimiter can disappear (e.g. 3379,050). Never invent digits.
    if not re.fullmatch(r'[+-]?(?:\d{1,8}|\d{1,5},\d{3}|\d{1,2},\d{3},\d{3})',s):return
    sign=-1 if s.startswith('-') else 1 if s.startswith('+') else 0
    return abs(int(s.replace(',',''))),sign

def checked(receipt):
    if not isinstance(receipt,dict):return False
    v,c,n=(receipt.get(k) for k in ('value','cost','winnerNet'))
    return (good_pair(v,c) and type(n)==int and v-c==n)

def good_pair(v,c):
    return (type(v)==int and type(c)==int and 0<v<40000000 and 0<c<40000000
            and not v%50 and not c%100)

def read_amounts(words,polarity):
    amounts=[]
    for j,word in enumerate(words):
        number=parse(word)
        if not number:
            amounts.append(None);continue
        n,sign=number
        if j!=2:
            amounts.append(n if sign>=0 else None)
        elif not n:
            amounts.append(0)
        elif sign and polarity and sign!=polarity:
            amounts.append(None)
        else:
            direction=sign or polarity
            amounts.append(n*direction if direction else None)
    return amounts

def payouts_pending(im):
    """Only veto a receipt on the known 3-seat panel with an empty payouts row."""
    import numpy as np
    # Badge colours vary by seat. Require all three distinct badge positions.
    for x in (218,278,338):
        badge=im[326:333,x-15:x+15]
        if np.count_nonzero(badge.max(2)-badge.min(2)>90)<60:
            return False
    # The amounts appear only after the reveal. Neutral zero digits count too.
    return np.count_nonzero(im[338:350,190:366].max(2)>90)<8

def net_color(im):
    import numpy as np
    # Compare chroma, not just brightness. Red negative and green positive
    # digits are isolated from the dark backing and the white caption.
    b,g,r=np.moveaxis(im[257:276,224:327].astype('int16'),2,0)
    red=r-np.maximum(g,b);green=g-np.maximum(r,b)
    neg=int((red>32).sum());pos=int((green>32).sum())
    sign=-1 if neg>=34 and neg>5*pos else 1 if pos>=34 and pos>5*neg else 0
    # The unscaled 22-pixel line often preserves the minus sign that the
    # threefold resize joins to the leading digit.
    return sign,im[256:278,224:327]

def read_fields(reader,im,boxes,ocr):
    words=reader.ocr(im,boxes)
    sign,patch=net_color(im)
    vals=read_amounts(words,sign)
    confidence=[float(w[1]) for w in words]
    reader.audit.update(receipt_primary=list(vals),net_color=sign)
    floor=getattr(getattr(reader,'live',None),'high',0) or 0
    reader.audit['receipt_bid_floor']=floor
    def matches(v):
        a,b,n=v
        return good_pair(a,b) and b>=floor and n is not None and a-b==n
    if not matches(vals):
        # Retry the two black amounts and coloured amount independently.
        # Only the OCR of the third field can supply a net. The arithmetic
        # is a check on the three observations, never a source of a reading.
        retry=[]
        for index in range(3):
            # A high-confidence suffix can be missing a leading digit.
            # Even an internally valid amount needs a wider crop if its
            # arithmetic, colour or the last confirmed bid contradicts it.
            if index==0 and vals[0] is not None and confidence[0]>=.84 and vals[0]%50==0:continue
            retry.append(index)
        variants=[[],[],[]]
        rects=[]
        for j in retry:
            x,y,a,b=boxes[j]
            if j==2:rects.extend([(232,258,319,276),(218,255,336,279)])
            else:rects.extend([(x-3,y+1,a+3,b-1),(x+2,y+2,a-2,b-2)])
        reads=reader.ocr(im,rects)
        for j,index in enumerate(retry):variants[index].extend(reads[2*j:2*j+2])
        if patch is not None:
            import numpy as np
            last=getattr(reader,'net_patch',None)
            if last is None or not np.array_equal(last[0],patch):
                import cv2 as cv
                bright=cv.resize(patch.max(2),None,fx=3,fy=3,interpolation=cv.INTER_CUBIC)
                last=patch.copy(),ocr(reader.engine,[patch,cv.cvtColor(bright,cv.COLOR_GRAY2BGR)])
                # A joined minus and first digit can survive both brightness
                # crops. Isolate the signed colour channel on a light field.
                if sign and not any(matches([vals[0],vals[1],read_amounts([w]*3,sign)[2]])
                                    for w in last[1] if w[1]>=.70):
                    b,g,r=np.moveaxis(patch.astype('int16'),2,0)
                    ink=r-np.maximum(g,b) if sign<0 else g-np.maximum(r,b)
                    ink=np.maximum(ink,0)
                    if ink.max()>32:
                        line=255-np.uint8(255.*ink/ink.max())
                        line=cv.resize(line,None,fx=2,fy=2,interpolation=cv.INTER_CUBIC)
                        extra=ocr(reader.engine,[cv.cvtColor(line,cv.COLOR_GRAY2BGR)])
                        last=last[0],[*last[1],*extra]
                reader.net_patch=last
            variants[2].extend(last[1])
        candidates=[]
        for j,extra in enumerate(variants):
            values={vals[j]:confidence[j]} if vals[j] is not None else {}
            for w in extra:
                if w[1]<.70:continue
                v=read_amounts([w]*3,sign)[j]
                if v is not None:values[v]=max(values.get(v,0),float(w[1]))
            candidates.append(values)
        ok=[(a,b,n) for a in candidates[0] for b in candidates[1] for n in candidates[2] if matches((a,b,n))]
        if len(ok)==1:
            vals=list(ok[0]);confidence=[candidates[j][v] for j,v in enumerate(vals)]
            reader.audit['receipt_retry']=[vals[2],confidence[2]]
        elif len(ok)>1:
            vals=[None,None,None];reader.audit['receipt_ambiguous']=True
        else:
            # Never promote the difference to a verified net on failure.
            if vals[1] is not None and vals[1]<floor:
                valid={c:q for c,q in candidates[1].items() if c>=floor and c%100==0 and q>=.84}
                if len(valid)==1:
                    vals[1],confidence[1]=next(iter(valid.items()))
                    reader.audit['cost_retry']=vals[1]
            for j in (0,1):
                if vals[j] is None and len(candidates[j])==1:
                    vals[j],confidence[j]=next(iter(candidates[j].items()))
        reader.audit['receipt_candidates']=[len(v) for v in candidates]
    reader.audit.update(receipt_numbers=vals,confidence=confidence)
    return vals if matches(vals) else None

class FinalValue:
    """A final plateau is usable for gross calibration, not for profit.
    Repeated OCR of identical pixels is temporal persistence only."""
    def __init__(self):
        self.begin=None;self.last=None;self.start=None;self.pair=None;self.n=0
        self.signed=None;self.reason='no_settlement';self.min_score=1.
        self.bids=0
        self.inferred={}
        self.polarity=0

    def feed(self,ms,obs,floor=0,bid_floor=0):
        if self.begin is None:self.begin=ms
        if obs.get('payouts_pending'):
            self.n=0;self.reason='payouts_pending';return
        digits=obs.get('receipt_numbers') or ()
        conf=obs.get('confidence')
        if len(digits)!=3 or not isinstance(conf,(list,tuple)) or len(conf)<2:
            self.n=0;self.reason='unreadable';return
        v,c,net=digits
        self.bids=max(self.bids,bid_floor or 0,obs.get('receipt_bid_floor') or 0)
        self.polarity=obs.get('net_color',0)
        # Different animation totals supply independent arithmetic checks.
        # Never count repeated frames with identical digits as extra votes.
        if (type(v)==type(c)==type(net)==int and v>0 and c>0 and len(conf)>=3
            and conf[0]>=.85 and conf[2]>=.65 and self.polarity*net>0
            and not obs.get('receipt_ambiguous')):
            implied=v-net
            if (0<implied<40000000 and implied%100==0 and implied>=self.bids
                and c<self.bids and str(implied).endswith(str(c))):
                self.inferred.setdefault((c,implied),set()).add(v)
        if not good_pair(v,c) or min(conf[:2])<.84 or v<(floor or 0) or obs.get('receipt_ambiguous'):
            self.n=0;self.reason='unreliable_pair';return
        if self.n==0 or (v,c)!=self.pair or ms-self.last>500 or ms<self.last:
            self.pair=(v,c);self.start=ms;self.n=0;self.signed=None;self.min_score=1.
        self.n+=1;self.last=ms;self.min_score=min(self.min_score,*conf[:2])
        if net is not None:
            if abs(v-c)!=abs(net):self.signed='conflict'
            elif net!=v-c and self.signed!='conflict':self.signed='sign_conflict'
        self.reason=self.signed or ('missing_net' if net is None else 'unconfirmed')
    def label(self):
        # Require a persistent end-of-receipt plateau, not a maximum, a
        # count-up prefix, or a lucky arithmetic match during animation.
        if self.n<8 or self.last-self.start<1200 or self.last-self.begin<1500 or self.signed=='conflict':return
        value,cost=self.pair
        flags={}
        if cost<self.bids:
            options=[(k,len(ys)) for (seen,k),ys in self.inferred.items()
                     if seen==cost and len(ys)>=3 and k>=self.bids and (value-k)*self.polarity>0]
            if len(options)!=1:
                return dict(value=value,cost=None,source='gross_only',reason='below_bid',
                            frames=self.n,spanMs=self.last-self.start,minConfidence=round(self.min_score,3))
            cost,n=options[0]
            flags.update(costSource='animation',costChecks=n,estimatedNet=value-cost)
        return dict(value=value,cost=cost,source='stable_pair',frames=self.n,
                    spanMs=self.last-self.start,minConfidence=round(float(self.min_score),3),reason=self.reason,**flags)

def outcome(receipt,tracker,end):
    if end=='settle' and checked(receipt):
        return dict(value=receipt['value'],cost=receipt['cost'],source='full')
    if receipt is None and end in ('settle','round_reset'):
        return tracker.label()

