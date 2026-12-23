"""Identify observed same-room prices, not advisor recommendations.

The peak may persist for hundreds of frames. Keep one sample per reached
price. An intervening user bid censors a rival-vs-rival response. Missing
or conflicting results never count as a refusal.
"""
from itertools import groupby
from pathlib import Path
import json,os
from settlement import checked,good_pair
from game_rules import VENUES, recorded_venue

def read_frames(rows):
    seq=[];settle=None
    for row in rows:
        if 'state' not in row:continue
        if row.get('phase')=='settle' and settle is None:settle=row.get('t')
        if row.get('phase')!='bid':continue
        m=row['model'];s=row['state'];a=s.get('observed',{})
        seq.append([row['t'],s.get('round'),s.get('room'),m.get('highest'),m.get('leading'),
                     m.get('remaining'),m.get('spent'),a.get('step'),a.get('accepted'),
                     (m.get('hist')or{}).get('mean'),(m.get('economics')or{}).get('reply'),m.get('bid')])
    return seq,settle

def closing(g):
    if g.get('end') not in ('settle','round_reset'):return
    rec=g.get('receipt')
    if g.get('eligible') and checked(rec):return rec
    val=g.get('valuation') or {}
    if (g.get('valueEligible') and not rec and not val.get('costSource') and val.get('source')=='stable_pair'
        and val.get('reason') in ('missing_net','unconfirmed') and val.get('frames',0)>=8
        and val.get('minConfidence',0)>=.84 and val.get('spanMs',0)>=1200
        and good_pair(val.get('value'),val.get('cost'))):return val

def extract(g,timeline,settle):
    if g.get('end') not in ('settle','round_reset'):return []
    rules=VENUES.get(recorded_venue(g))
    if not rules:return []
    STEP,START=rules.increment,rules.start
    accepted=[r for r in timeline if r[2] is True and r[7]==STEP and r[8] is True
              and type(r[3]) is int and r[3]>=START and rules.legal_price(r[3])
              and type(r[4]) is bool and type(r[5]) is int and 0<=r[5]<=5
              and r[1] in (2,3,4) and (settle is None or r[0]<settle)]
    path=[]
    for price,frames in groupby(accepted,key=lambda r:r[3]):
        raw=list(frames)
        # Badge and attempts lag the price by one or two frames. Use a
        # consistent plateau; a tie between leaders is not a training case.
        stable=[]
        for ident,run in groupby(raw,key=lambda r:(r[4],r[5],r[1])):
            part=list(run)
            if len(part)>=2 and any(0 < b[0]-a[0] <= 1200 for a,b in zip(part,part[1:])):
                stable.append(part)
        if not stable:continue
        part=max(stable,key=len)
        if any(u[0][4]!=part[0][4] and 2*len(u)>=len(part) for u in stable):continue
        t,stage,room,p,own,left,spent,step,ok,mean,prob,offer=part[0]
        if own and left==5:continue
        if path and (p<=path[-1]['price'] or stage!=path[-1]['stage'] or left>path[-1]['left']):return []
        path.append(dict(price=p,own=own,left=left,stage=stage,start=t,end=part[-1][0],
                         spent=spent+rules.entry if spent is not None else None,mean=mean,reply=None,reason='unresolved'))
    if not path:return []
    final=closing(g)
    # The last screen sometimes switches to settlement just as the last
    # attempt lands. An explicit verified win exactly ONE tick above a
    # stable rival with the same known fees leaves no intermediate bid.
    last=path[-1]
    if (final and final.get('won') is True and settle is not None and
        not last['own'] and last['left']==1 and type(last['spent']) is int
        and all(x['spent']==last['spent'] for x in path)
        and last['price']+STEP+last['spent']==final['cost']
        and accepted[-1][3]==last['price']):
        path.append(dict(last,price=last['price']+STEP,own=True,left=0,
                         start=settle-1,end=settle-1,inferred=True))
    for i,b in enumerate(path):
        if i:
            prev=path[i-1]
            b['jump']=b['price']-prev['price']
            if b['own'] and not b.get('inferred') and prev['offer']==b['price'] and not prev['own']:
                b['forecast']=prev['prob'];b['forecastMean']=prev['mean']
        # Predictions are diagnostics only; never used to label the event.
        b['prob']=b['offer']=None
        for r in reversed(accepted):
            if b['start']<=r[0]<=b['end'] and r[3]==b['price'] and r[10] is not None:
                b['prob'],b['offer']=r[10],r[11];break
        if i+1<len(path):
            nxt=path[i+1]
            if nxt['own']:
                b['reason']='intervened'
            elif nxt['left']!=b['left']:
                b['reason']='attempts_changed'
            else:
                b.update(reply=True,reason='higher',next=nxt['price'])
                # A gap in the capture can conceal intermediate bids.
                b['linked']=nxt['start']-b['end']<=1000
            continue
        if not final or settle is None or b['end']>=settle:continue
        if any(r[3]>b['price'] for r in accepted):continue
        cost=final['cost'];won=final.get('won')
        if b['own']:
            if won is False or b['spent'] is None or b['price']+b['spent']!=cost:continue
        elif won is True or not 0<=cost-rules.entry-b['price']<STEP:continue
        # Any higher legal bid exceeds the verified cost (or contradicts
        # an explicit winner). The winner's fee is not itself a bid.
        b.update(reply=False,reason='last_win' if b.get('inferred') else
                 'receipt' if won is not None else 'matched_cost')
    for b in path:
        del b['prob'],b['offer']
    return path

def legacy(folder,game):
    path=folder/'bid-history-v1'/(game+'.json')
    if not path.is_file() or path.is_symlink():return []
    data=json.loads(path.read_text(encoding='utf8'))
    return data['prices'] if data.get('id')==game else []

def backfill(folder):
    import journal
    target=folder/'bid-history-v1'
    target.mkdir(exist_ok=True)
    games=rows=0
    for meta in sorted((folder/'rounds').glob('*.json')):
        path=journal.locate(folder, meta.stem)
        if not journal.NAME.fullmatch(meta.stem) or meta.is_symlink() or not path.is_file() or path.is_symlink():continue
        g=json.loads(meta.read_text(encoding='utf8'))
        if g.get('id')!=meta.stem or 'bidHistory' in g:continue
        data=extract(g,*read_frames(journal.replay(path,True)['rows']))
        if not data:continue
        out=target/meta.name
        encoded=journal.encode(dict(id=meta.stem,prices=data))
        if not out.exists() or out.read_text(encoding='utf8')!=encoded:
            tmp=out.with_suffix('.tmp')
            tmp.write_text(encoded,encoding='utf8')
            os.replace(tmp,out)
        games+=1;rows+=len(data)
    print('backfilled',games,'games,',rows,'unique price plateaus')

if __name__=='__main__':
    import journal
    backfill(journal.ROOT)

