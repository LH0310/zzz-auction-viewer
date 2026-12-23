"""Build a portable snapshot from one append-only journal. No images or free text."""
import json
import re
from log_storage import open_log

from diagnostics import FLAGS, PHASES, REASONS
from game_rules import CARDS, CATS, GRADES, ITEMS, VENUES
from receipts import LABEL
from selection_evidence import Reveal

FORMAT = 'auction-diagnostic-1'
LIMIT = 32 * 1024 * 1024
SCENES = ('', '1/private', '1/public', '1/lot', '1/won', '2/buy')
CLOSED = ('', 'C', 'CB', 'CBA')


def number(x, maximum=100000000):
    return x if type(x) in (float, int) and 0 <= x <= maximum else None


def integer(x, maximum=100000000):
    return number(x, maximum) if type(x) is int else None


def choice(x, options):
    return x if isinstance(x, str) and x in options else None


def flag(x):
    return x if type(x) is bool else None


def card_id(x):
    return x if type(x) is int and x in CARDS else None


def objects(value):
    return [v for v in value if type(v) is dict] if type(value) is list else []


def tile(t):
    out = dict(x=integer(t['x'],11), y=integer(t['y'],9))
    if None in out.values():
        raise ValueError('position')
    if 'w' in t or 'h' in t:
        w,h = integer(t.get('w'),12), integer(t.get('h'),10)
        if not w or not h or w+out['x']>12 or h+out['y']>10:
            raise ValueError('shape')
        out.update(w=w,h=h)
    for key, allowed in [('q',tuple(GRADES)), ('c',CATS)]:
        if t.get(key) is not None:
            if choice(t[key],allowed) is None:
                raise ValueError('grade or category')
            out[key]=t[key]
    for key in ('dashed','region','topCell'):
        if t.get(key) is True:
            out[key]=True
    if 'itemId' in t:
        j=integer(t['itemId'],len(ITEMS)-1)
        if j is None or out.get('region') or out.get('dashed'):
            raise ValueError('item')
        q,c,w,h,_=ITEMS[j]
        if (out.get('q'),out.get('w'),out.get('h'))!=(q,w,h) or out.get('c',c)!=c:
            raise ValueError('item geometry')
        out['itemId']=j
    return out


def board(value):
    if type(value) is not list or len(value)>120:
        return None
    try:
        return [tile(t) for t in value]
    except (TypeError, KeyError, ValueError):
        return None


def facts(value):
    if type(value) is not dict:
        return None
    result={}
    for k,v in value.items():
        if not re.fullmatch('[0-9]{4,5}', k) or int(k) not in CARDS or CARDS[int(k)]['f']!=8:
            return None
        if (choice(v,tuple(GRADES)) if k=='8001' else number(v)) is None:
            return None
        result[k]=v
    return result


def scenario(s,m):
    a=s.get('observed') or {}
    meta=a.get('valuation_input') or {}
    reveal=Reveal.recorded(s)
    offers=[dict(id=card_id(c.get('id')), price=number(c.get('price')),
                 given=flag(c.get('given')), amount=number(c.get('amount')),
                 source=choice(c.get('source'),LABEL), sourceRound=integer(c.get('sourceRound'),4))
            for c in objects(a.get('offers'))[:3]] if 'offers' in a else None
    receipts=[dict(id=c['id'], source=choice(c.get('source'),LABEL.values()),
                   round=integer(c.get('round'),4), applied=flag(c.get('applied')),
                   partial=flag(c.get('partial')))
              for c in objects(m.get('clueLog'))[:64] if card_id(c.get('id'))] if 'clueLog' in m else None
    return dict(phase=choice(s.get('phase'),PHASES),venue=choice(s.get('venue'),VENUES),
                round=integer(a.get('round') or s.get('round'),4),hero=integer(s.get('hero'),12),
                closed=choice(meta.get('closed',s.get('closed')),CLOSED),
                confirmed=flag(meta.get('confirmed')), scene=choice(meta.get('scene'),SCENES),
                categories=list(reveal.categories),explicitCategories=list(reveal.explicit),randomGrades=reveal.random_grades,
                facts=facts(s.get('facts')),tiles=board(s.get('tiles')),
                offers=offers,receipts=receipts,spent=number(a.get('spent',m.get('spent'))),
                conflict=bool(s.get('venueConflict')))


def clean_frame(row,s,m,index):
    a=s.get('observed') or {}
    slow=a.get('slow_frame_ms') or {}
    sampling=a.get('sampling') or {}
    costs=sampling.get('costs') or {}
    stats={k:number(sampling.get(k)) for k in ('workers','completed','batchBudget','elapsedMs',
                                               'epoch','samplesPerSec','effectivePerSec','meanJobMs','rejected','inFlight','layouts') if k in sampling}
    stats.update({k:number(costs.get(k)) for k in ('inferMs','quoteMs','mergeMs','queueAndTransferMs','cpuMs','gpuWeightCalls','nativeBatches') if k in costs})
    gpu=choice(sampling.get('weightGpu'),('checking','ready','cuda','busy','cpu'))
    if gpu:stats['weightGpu']=gpu
    q=m.get('q')
    reason=s.get('issue') or a.get('unstable_grid') or m.get('reason')
    return dict(seq=integer(row['seq']),t=integer(row.get('t')),ms=integer(row.get('ms')),
                sampling=stats or None,valuationCallMs=integer(a.get('valuationCallMs')),
                input=index,ocr=integer(slow.get('ocr',(a.get('ocr_counts') or {}).get('ms'))),
                grid=integer(slow.get('grid')),read=integer(slow.get('read')),
                flags=[k for k in FLAGS if a.get(k)],
                issue=choice(reason,REASONS) or ('other' if s.get('issue') else None),
                error=bool(m.get('error')), runtime=choice(m.get('gridRuntime') or a.get('grid_runtime'),('cuda','numpy-cpu')),
                batches=integer((m.get('progress') or {}).get('batches')),
                q=[number(v) for v in q] if type(q) is list and len(q)==4 else None,
                cap=number(m.get('cap')),highest=number(m.get('highest')))


def export_match(path,active=False):
    """Read only bytes already present at click time. State and model deltas are independent."""
    inputs=[]; frames=[]; lookup={}; by_seq={}
    data=dict(format=FORMAT, version=None, build=None, status='active' if active else 'incomplete',
              skipped=0, inputs=inputs, frames=frames)
    s=m=None
    with open_log(path) as (f, remaining):
        while remaining:
            line=f.readline(min(remaining,4*1024*1024))
            if not line:
                raise ValueError("truncated journal")
            remaining-=len(line)
            if not line.endswith(b'\n') and remaining:
                raise ValueError('oversized record')
            try:
                row=json.loads(line)
                kind=row['event']
                if kind=='start':
                    v=row.get('version')
                    if isinstance(v,str) and re.fullmatch(r'v?\d{1,5}(?:\.\d{1,5}){0,2}',v):
                        data['version']=v
                    data['build']=integer(row.get('build'),99999)
                elif kind=='hardware':
                    from hardware import sanitize
                    t=integer(row.get('t'))
                    metrics=sanitize(row.get('metrics'))
                    if metrics and t is not None and len(data.get('hardware',()))<3600:
                        data.setdefault('hardware',[]).append(dict(t=t,**metrics))
                elif kind=='benchmark':
                    from benchmark import clean
                    result=clean(row.get('metrics'))
                    if result:data['benchmark']=result
                elif kind=='frame':
                    s=row.get('state',s)
                    m=row.get('model',m)
                    if not isinstance(s,dict) or not isinstance(m,dict) or not integer(row.get('seq')):
                        raise ValueError('missing snapshot')
                    item=scenario(s,m)
                    token=json.dumps(item,ensure_ascii=False,separators=(',',':'))
                    index=lookup.get(token)
                    frame=clean_frame(row,s,m,index)
                    if index is None:
                        frame['input']=lookup[token]=len(inputs)
                        inputs.append(item)
                    frames.append(frame)
                    by_seq[frame['seq']]=frame
                elif kind=='display' and row.get('seq') in by_seq:
                    by_seq[row['seq']].update(latency=integer(row.get('latency')),display=choice(
                        row.get('action'),('shown','hold','budget','slow','frozen','withdraw','stale','muted','ratio')))
                elif kind=='end':
                    data['status']='ended'
            except (ValueError,TypeError,KeyError,AttributeError,RecursionError):
                data['skipped']+=1
                s=m=None
            if len(frames)>60000 or len(inputs)>6000:
                raise ValueError('too many frames')
    if not frames:
        raise ValueError('empty journal')
    raw=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    if len(raw)>LIMIT:
        raise ValueError('oversized snapshot')
    return raw
