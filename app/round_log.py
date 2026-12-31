"""Local per-round observations and prequential Bayesian coverage diagnostics."""
from pathlib import Path
from collections import defaultdict,Counter
import json,os,math
import journal
from valuation.calibrate import Bias,RoomPrices
from continuation import Continuation
from selection_evidence import Reveal
import market_log
from game_rules import PUBLIC, recorded_venue, VENUES, current_match
from decision import opponents

def stage(phase,model):
    if phase=='bid':return 'bid'
    if phase=='pub':return 'public'
    if phase in ('buy','lot'):
        if model.get('cards'):return phase
        if model.get('mode')=='read' and model.get('title','').startswith(('已购','竞得','竞拍结果')):
            return 'private' if phase=='buy' else 'won'

from settlement import checked,good_pair

def reply_trials(rows,receipt,entry=0):
    """Link a displayed offer to a later, confirmed lead at that exact price.
    Only retrospective diagnostics. Unknown outcomes must not become failures.
    """
    shown={x['seq'] for x in rows if x.get('display')=='shown' and 'seq' in x}
    waiting=None;prev=None;open_trial=None;trials=[]
    for x in rows:
        if 'state' not in x or x.get('phase')!='bid':continue
        m=x['model']
        high=m.get('highest');left=m.get('remaining');own=m.get('leading')
        if high is None or left is None or type(own)!=bool:
            prev=None
            continue
        key=high,left,own
        stable=key==prev
        prev=key
        if stable and open_trial and high>open_trial['price']:
            if own is False:
                open_trial.update(reply=True,nextPrice=high)
            open_trial=None
        if own:
            if (waiting and stable and high==waiting['price'] and left==waiting['left']-1
                and 0<x['t']-waiting['t']<=5000):
                open_trial=waiting
                trials.append(waiting)
                waiting=None
        else:
            ev=m.get('economics') or {}
            if x.get('seq') in shown and m.get('bid') and ev.get('reply') is not None:
                waiting=dict(price=m['bid'],left=left,t=x['t'],previous=high,
                    probability=ev['reply'],rebateDriven=ev['rebateDriven'],
                    round=x.get('round'),boardMean=ev.get('boardMean'),marketMean=ev.get('marketMean'),
                    minimum=ev.get('minimum'),minProbability=ev.get('minReply'),priceRank=ev.get('priceRank'),
                    belowCost=round(1-float(m['risk']['cover']),5) if (m.get('risk') or {}).get('cover') is not None else None,
                    spent=m.get('spent'),reply=None)
            elif waiting and (high!=waiting['previous'] or left!=waiting['left']):
                waiting=None
    if (open_trial and checked(receipt) and receipt.get('won') is True
        and open_trial['spent'] is not None
        and receipt['cost']==open_trial['price']+open_trial['spent']+entry):
        open_trial['reply']=False
    return trials

def lot_badges(previous, row):
    """Freeze badge evidence available at this frame, never use the eventual winner."""
    state = row["state"]
    vision = state.get("seatVision") or {}
    leaders = [None] * 3
    result = dict(leaders=leaders, zero=vision.get("zero") or [])
    if not previous or not 0 < row["t"] - previous["t"] <= 1200:
        return result
    prior = previous["state"]
    if prior.get("phase") != "lot" or prior.get("round") != state.get("round"):
        return result
    offers = state["observed"].get("offers") or []
    before = prior["observed"].get("offers") or []
    old = prior.get("seatVision") or {}
    if len(offers) != 3 or len(before) != 3:
        return result
    for i, (a, b, seat, last) in enumerate(zip(
        offers, before, vision.get("leaders") or (), old.get("leaders") or ()
    )):
        if (a.get("id") and a["id"] == b.get("id") and a.get("price")
                and a["price"] == b.get("price") and type(seat) is int
                and seat in (1, 2, 3, 4) and seat == last):
            leaders[i] = seat
    return result


def extract(path):
    start=next(journal.records(path),{})
    if start.get('event')!='start' or start.get('id')!=path.stem:return
    replay=journal.replay(path,True)
    if replay['end']=='interrupted':return
    previous_frame=None
    repeat_hits={}
    venues=set();conflict=False;tagged=False
    stages={};last=None;observations={};rounds=set();initiator=None;inventory=None
    for x in replay['rows']:
        if 'state' not in x:continue
        previous,previous_frame=previous_frame,x
        s=x['state'];m=x['model'];o=s.get('observed',{});r=s.get('round')
        if 'venue' in s:tagged=True
        if s.get('venue'):venues.add(s['venue'])
        if s.get('venueConflict'):conflict=True
        if not s.get('room') or not r:continue
        if x['phase']=='settle':
            if o.get('inventory'):inventory=o['inventory']
            continue
        if x['phase'] not in ('buy','lot','pub','bid'):continue
        if m.get("repeatBox") and not m.get("transition"):
            repeat_hits[f'{r}/{x["phase"]}']=dict(m["repeatBox"],t=x["t"],cap=m.get("cap"))
        rounds.add(r)
        if m.get('initiator'):initiator=m['initiator']
        reveal = Reveal.recorded(s)
        # Retain a final round state even when no price could be offered.
        if s.get('tiles') and not s.get('issue'):
            observations[r]=dict(t=x['t'],hero=s.get('hero'),rd=r,facts=s['facts'],tiles=s['tiles'],
                                 receipts=m.get('receipts',[]),spent=m.get('spent'),**reveal.fields())
        tag=None if m.get('partial') else stage(x['phase'],m)
        q=m.get('q')
        if (not tag or s.get('issue') or m.get('error') or m.get('mode') in ('wait','stop','done')
            or not q or len(q)!=4 or list(q)!=sorted(q) or (tag=='public' and not m.get('title','').startswith('公示 · '))):
            last=None;continue
        fingerprint=(r,tag,q,s['facts'],s['tiles'],reveal)
        repeat=last==fingerprint;last=fingerprint
        if not repeat:continue
        key=str(r)+'/'+tag
        snap=dict(t=x['t'],hero=s.get('hero'),opponents=o.get('opponent_skills'),q=q,
                  closed=s['closed'],facts=s['facts'],tiles=s['tiles'],spent=m.get('spent'),
                  baseQ=m.get('baseQ'),subsetNote=m.get('subsetNote'),unstable=bool(o.get('unstable_grid') or o.get('deferred_marks') or o.get('unverified_rare')),
                  offers=o.get('offers',[]),cards=m.get('cards'),title=m['title'],cap=m.get('cap'),
                  ess=m.get('ess'),hist=m.get('hist'),receipts=m.get('receipts',[]),clueLog=m.get('clueLog',[]),
                  timePlan=m.get('timePlan'),secondsLeft=m.get('secondsLeft'))
        if tag=="bid" and m.get("rushSignal"):
            snap.update(rushBase=m.get("rushBase"),rushSignal=m["rushSignal"])
        if tag=="lot" and s.get("venue")=="富豪场":
            try:
                snap["lotBadges"]=lot_badges(previous,x)
            except (KeyError,TypeError,AttributeError,ValueError):
                snap["lotBadges"]=dict(error="unread")
        snap.update(reveal.fields())
        if key not in stages:stages[key]=dict(first=snap)
        stages[key]['last']=snap
    rec=replay.get('receipt')
    eligible=bool(replay['end']=='settle' and checked(rec) and not replay['errors'] and stages)
    val=replay.get('valuation')
    value_eligible=bool(stages and not replay['errors'] and
        (eligible or val and val['source']=='stable_pair' and val['reason']!='sign_conflict'))
    obj=dict(schema=2,valuation=val,valueEligible=value_eligible,
                replyTrials=reply_trials(replay['rows'],rec if eligible else None),
                settlementStatus=replay['settlementStatus'],settlementFrames=replay['settlementFrames'],id=path.stem,version=start.get('version'),date=start['date'],end=replay['end'],
                rounds=sorted(rounds),lastRoundStates=observations,stages=stages,initiator=initiator,
                eligible=eligible,receipt=rec if checked(rec) else None,inventory=inventory)

    if repeat_hits:obj["repeatHits"]=repeat_hits
    if tagged:
        room=next(iter(venues)) if not conflict and len(venues)==1 else None
        rules=VENUES.get(room)
        obj.update(venue=room if rules else None,entryFee=rules.entry if rules else None)
        if not rules:
            obj.update(eligible=False,valueEligible=False,replyTrials=[])
        elif rules.entry:
            obj['replyTrials']=reply_trials(replay['rows'],rec if eligible else None,rules.entry)
    from seat_log import restore_bids
    restore_bids(replay['rows'],replay.get('attempts',[]),replay.get('leaders',[]))
    obj['bidHistory']=market_log.extract(obj,*market_log.read_frames(replay['rows']))
    from seat_log import attach
    attach(obj,replay['rows'],conflict)
    final=market_log.closing(obj)
    if final:
        for tag,recorded_pair in stages.items():
            if not tag.endswith('/bid'):continue
            sample=recorded_pair.get('last',{}).get('rushSignal')
            if sample:
                value=final["value"]
                obj["rushAudit"]=dict(sample,truth=value,baseError=abs(sample["baseMean"]-value),
                                      adjustedError=abs(sample["adjustedMean"]-value))
    return obj

def save(path,collection=None,shadow=None,rival_history=None):
    obj=extract(path)
    if obj is None:return
    if collection is not None and obj['end'] in ('settle','round_reset'):
        try:collection.finish(obj,path.parent)
        except Exception as err:obj['stockError']=type(err).__name__
    if rival_history and obj.get("venue")=="富豪场":
        try:
            from decision.rival_table import simulate
            obj["rivalAudit"]=simulate(obj,rival_history)
        except Exception as err:
            obj["rivalAudit"]=dict(status="error",reason=type(err).__name__)
    if obj.get('stock'):
        from learning_gate import assess
        obj['learningReview']=assess(obj)[1]
    try:
        if shadow:
            obj['comparison']=shadow.finish(obj)
        else:
            # Rebuilding old round metadata cannot recreate live decisions.
            old=path.parent/'rounds'/(path.stem+'.json')
            prev=json.loads(old.read_bytes()) if old.is_file() else {}
            if 'comparison' in prev and prev.get('id')==obj.get('id') and prev.get('receipt')==obj.get('receipt') and prev.get('valuation')==obj.get('valuation') and prev.get('venue')==obj.get('venue'):
                obj['comparison']=prev['comparison']
    except Exception as exc:
        obj['comparison']=dict(status='error',reason=type(exc).__name__)
    folder=path.parent/'rounds'
    folder.mkdir(exist_ok=True)
    target=folder/(path.stem+'.json')
    tmp=target.with_suffix('.tmp')
    tmp.write_text(journal.encode(obj),encoding='utf8')
    os.replace(tmp,target)
    return obj

class Coverage:
    """One historical vote per match and round/stage. Dirichlet(2,16,2)."""
    def __init__(self,rules=PUBLIC):
        self.rules=rules
        self.repeat_index=None
        self.stage_errors = defaultdict(dict)
        from item_prior import Ledger
        from valuation.order import TailHistory
        self.rival_history={}
        self.tails=TailHistory();self.hybrid_rows={};self.clue_paths={}
        self.items=Ledger();self.market=opponents.Ledger(rules)
        self.bias=Bias();self.transitions=Continuation();self.prices=RoomPrices()
        self.games=set();self.counts=defaultdict(Counter);self.scores=[];self.partial=Counter()
    def prediction(self,key):
        c=self.counts.get(key,{})
        n=sum(c.values())
        return dict(n=n,inside=c.get('inside',0),valueOnly=self.partial[key],cover=(16+c.get('inside',0))/(20+n),
                    low=(2+c.get('low',0))/(20+n),high=(2+c.get('high',0))/(20+n))
    def add(self,obj):
        if not obj or not isinstance(obj,dict):return
        if not current_match(obj):return
        if recorded_venue(obj)!=self.rules.name:return
        self.items.learn(obj)
        review=self.items.reviews.get(obj['id'],{})
        if review.get("status")=="accepted":
            from game_rules import WEALTHY, GRADES
            if self.rules==WEALTHY:
                from stock import amount
                if self.repeat_index is not None:self.repeat_index.learn(obj,review)
                items=obj["stock"]["items"]
                self.hybrid_rows[obj["id"]]=tuple(sum(i["q"]==q for i in items) for q in GRADES)+(sum(i["w"]*i["h"] for i in items),amount(obj))
        clean=not review.get("conflicts")
        # Keep actual price transitions. A forecast attached to a disputed
        # board is not a reliable covariate of the opponent response.
        market=obj
        if not clean and isinstance(obj.get("bidHistory"),list):
            market=dict(obj,bidHistory=[dict(row,mean=None,forecastMean=None)
                                        for row in obj["bidHistory"] if isinstance(row,dict)])
        self.market.learn(market)
        if obj['id'] in self.games or not obj.get('stages'):return
        self.transitions.learn(obj,self.rules.name)
        if clean and obj.get("eligible") and self.rules.name == "富豪场":
            from decision.clue_value import past_path
            from decision.rival_table import learn
            self.rival_history[obj["id"]]=learn(obj)
            self.clue_paths[obj["id"]] = (max(obj.get("rounds") or [0]), past_path(obj))
        if clean:self.tails.learn(obj)
        partial=False
        if obj.get('eligible') and checked(obj.get('receipt')):
            y=obj['receipt']['value']
        else:
            v=obj.get('valuation') or {}
            if not (obj.get('valueEligible') and not obj.get('receipt') and obj.get('schema')==2
                    and obj.get('end') in ('settle','round_reset') and v.get('source')=='stable_pair'
                    and v.get('reason') in ('missing_net','unconfirmed') and v.get('spanMs',0)>=1200
                    and v.get('frames',0)>=8 and v.get('minConfidence',0)>=.84
                    and good_pair(v.get('value'),v.get('cost'))):return
            y=v['value'];partial=True
        self.games.add(obj['id'])
        self.prices.learn(obj['id'],y,partial)
        if not clean:return
        self.bias.learn(obj['id'],obj['stages'].get('4/bid',{}).get('first'),y,partial)
        for key,entry in obj['stages'].items():
            lo,_,_,hi=entry['first']['q']
            if (not partial and (obj.get("stock") or {}).get("verified")
                    and (obj.get("valuation") or {}).get("value") == y):
                self.learn_reference(obj["id"], key, entry.get("last"), y)
            outcome='low' if y<lo else 'high' if y>hi else 'inside'
            p=self.prediction(key)
            self.scores.append((key,obj['id'],p['n'],(p['cover']-int(outcome=='inside'))**2))
            self.counts[key][outcome]+=1
            if partial:self.partial[key]+=1
    def train_before(self,folder,game):
        from game_rules import WEALTHY
        if self.rules==WEALTHY:
            from repeat_box import load
            self.repeat_index=load(game)
        for path in sorted((folder/'rounds').glob('*.json')):
            if path.stem>=game or not journal.NAME.fullmatch(path.stem) or path.is_symlink():continue
            try:
                obj=json.loads(path.read_text(encoding='utf8'))
                if obj.get('id')==path.stem:
                    if not current_match(obj):continue
                    if recorded_venue(obj)!=self.rules.name:continue
                    if 'bidHistory' not in obj and self.rules==PUBLIC:
                        try:obj['bidHistory']=market_log.legacy(folder,path.stem)
                        except (OSError,ValueError,TypeError,KeyError):pass
                    self.add(obj)
            except (OSError,ValueError,TypeError,KeyError):continue
    def learn_reference(self, game, key, snap, value):
        from game_rules import NEWCOMER_RULES
        if self.rules != NEWCOMER_RULES or not snap or not self.usable(snap):
            return
        median = snap["q"][2]
        error = max(-.35, min(.35, (value - median) / median))
        self.stage_errors[key][game] = (snap.get("hero"), error)

    @staticmethod
    def usable(model):
        q = model.get("q")
        return (isinstance(q, (list, tuple)) and len(q) == 4
                and all(type(v) is int and v >= 0 for v in q)
                and q[0] <= q[1] <= q[2] <= q[3] and q[0] < q[3] and q[2] > 0
                and not any(model.get(k) for k in ("unstable", "subsetNote", "partial",
                                                    "repeatBox", "cellPrice", "archived")))

    def reference(self, game, state, model):
        """Display only. One previous settlement per game, never the active box."""
        from game_rules import NEWCOMER_RULES, CATS
        if (self.rules != NEWCOMER_RULES or state.get("venue") != self.rules.name
                or state.get("issue") or state.get("venueConflict") or not state.get("room")
                or model.get("mode") in ("stop", "done") or not self.usable(model)):
            return
        observed = state.get("observed") or {}
        if any(observed.get(k) for k in ("unstable_grid", "value_conflict", "skill_transition",
                                          "unverified_rare", "deferred_marks", "grid_suspended",
                                          "picker_open", "disputed_rare")):
            return
        hero = state.get("hero")
        note = model.get("gridNote")
        if note:
            cats = observed.get("skill_categories") or ()
            if (hero != 5 or not cats or not all(c in CATS for c in cats)
                    or note != "已按整类揭示估值（" + "、".join(cats) + "）"):
                return
        phase = model.get("phase")
        tag = stage(phase, model)
        if not tag or phase not in ("buy", "pub", "lot"):
            return
        rows = self.stage_errors.get(str(model.get("round")) + "/" + tag, {})
        keys = sorted((k for k in rows if k < game), reverse=True)[:60]
        if len(keys) < 12:
            return
        # Half-life of 18 games. Shrink sparse same-role histories toward zero.
        total, weight = 0., 5.
        for age, key in enumerate(keys):
            role, error = rows[key]
            w = .5 ** (age / 18) * (1. if hero == role else .4)
            total += w * error
            weight += w
        low, _, median, high = model["q"]
        bound = min(.15 * median, .25 * (high - low))
        change = max(-bound, min(bound, median * total / weight))
        return dict(gross=round(min(high, max(low, median + change))), samples=len(keys))

    def describe(self,model):
        tag=stage(model.get('phase'),model)
        if tag and model.get('q') and model.get('round'):
            return self.prediction(str(model['round'])+'/'+tag)

if __name__=='__main__':
    import argparse,tempfile
    cli=argparse.ArgumentParser()
    cli.add_argument('--backfill',action='store_true')
    opts=cli.parse_args()
    if opts.backfill:
        done=0;rounds=0;issues=0
        for p in reversed(journal.paths()):
            try:
                obj=save(p)
                if obj:done+=1;rounds+=len(obj['rounds'])
            except (ValueError,TypeError,KeyError,OSError):issues+=1
        print('completed games, observed rounds, errors',done,rounds,issues)
    c=Coverage();c.train_before(journal.ROOT,'9999')
    print('gross calibration games',len(c.games))
    for k in sorted(c.counts):
        print(k,dict(c.counts[k]),round(c.prediction(k)['cover'],3))

