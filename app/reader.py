"""Local-only display advice. Image archives are opt-in."""
from profile_mode import ART
import os,time,re
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, thread_time
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from repeat_box import lookup, blend, strong_match
from game_rules import VENUES, PUBLIC, WEALTHY, BY_BUY, BY_STEP, MAX_RUSH_READING, MAX_CARD_READING
from game_rules import CARDS, CATS, GRADES, ITEMS, ROLES, coins, txt, reveal_fields
from infer import Bank
from selection_evidence import SkillReveals, CompleteReveals, clear_inferred
from valuation.support import Support
from valuation.ordered import SearchExhausted
from valuation import scene_live
from valuation.service import canonical_facts, represented
from valuation.service import Evidence, supported
from valuation.posterior import distribution as distribution, quantiles as quantiles
from presentation import PriceAxis, out, wait, valuation_view
from decision.rush import compare as compare_rush
from recognition.early import observe_fee
from recognition.numeric import NumericEvidence, feasible
from scan import matcher,cv as cv
from recognition.legacy import norm,ocr,mark,RapidOCR,board,faces
from recognition.reveal_guard import RoleEvidence
from recognition.grid import GridScan
from recognition.state import BoardState
from contour_v2 import decoder as grid_decoder
from group_reveals import ProgressiveGrades
from recognition.overlays import Frames,opening_badge,picker_open
from recognition.evidence import StableObjects,mask as tile_mask
from extract import RC,tag,ref
from recognition.livebid import STEPBOX, FEE, current_price
from collections import Counter
from receipts import Receipts,LABEL,CategoryVotes
from recognition import screen, cards, history_panel
from recognition.lot import Lot
from recognition.numbers import money, number, reference
from decision.final import ceiling, break_even
from decision.menu import choose, information_hint, MenuAdvice, quote_ids, second_purchase
from refine import Refinement, matching_stream, suspend_grid, resume_grid
from continuation import Continuation,describe
from outcome import opener,Inventory
from stock import Collection
from item_fingerprint import Identity, PictureReview, locate
from recognition.pictures import picture_count, outline_marks, picture_detail, largest_targets, displayed_pictures
from recognition.countdown import Countdown
from clue_feedback import Feedback, outline_detail
from settlement import read_fields,FinalValue,payouts_pending
SPARSE = '符合当前线索的样本太少，暂停估价'

def fact_value(k,v):
    op=CARDS[k]['args'][0]
    if k==8001:return str(v)+' 级'
    unit={1:'件',2:'币',3:'格',5:'币/件',7:'币/格'}.get(op,'')
    return f'{v:,} '+unit
def stable_num(vals):
    z=[v for v in vals if v is not None]
    if not z:return None
    return z[0] if len(set(z))==1 else None
def retain_tile_order(previous, tiles):
    """Keep the existing draw order only for a permutation of identical records."""
    if len(previous) != len(tiles) or previous == tiles:
        return tiles
    by_pos = {locate(t): t for t in tiles}
    if len(by_pos) != len(tiles):
        return tiles
    if all(by_pos.get(locate(t)) == t for t in previous):
        return [by_pos[locate(t)] for t in previous]
    return tiles


_free_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="free-clue")


class Reader:
 # Only viewers with the optional historical-box module bind repeat_index.
 def price_preview(self,info,post):
    # Recheck the current evidence. Never carry a prior price or an action
    # across a reveal. The display copy cannot authorize a purchase or rush.
    if (not getattr(self,'repeat_index',None)
        or self.issue or self.done or self.reset_vote or self.endVotes or self.audit.get('grid_suspended')
        or info.get('cellPrice') or info.get('repeatBox')
        or not self.key or self.key[2]!=self.compiled_facts()):
        return
    hit=lookup(self,info)
    if hit:
        display=info.copy()
        mixed=blend(display,hit,post)
        if mixed:return dict(mixed,q=display['q'])

 def __init__(self):
    from clue_preview import Preview
    self.clue_preview=Preview()
    self.stream=None
    self.refiner=Refinement()
    self.support=Support()
    self.receipt_markers=(ref(274),ref(630))
    self.receipt_titles=[matcher(s,(350,71,459,100)) for s in (274,630)]
    self.m=[matcher(sec,b)for sec,b in [(118,(465,16,516,34)),(142,(465,16,516,34)),(164,(465,16,516,34)),(240,(522,330,793,357)),(240,(322,16,380,34)),(274,(209,196,350,215)),(630,(389,382,466,404))]]
    threads=6 if os.name=="nt" and (os.cpu_count() or 1)>=24 else 3
    self.engine=RapidOCR(intra_op_num_threads=threads,inter_op_num_threads=1,rec_batch_num=5)
    self.reset()
 def reset(self):
    if self.stream:self.stream.reset()
    self.venue=None
    self._clear_grid()
    if getattr(self,"free_job",None):self.free_job[1].cancel()
    self.free_job=None
    self.free_seen=False;self.free_choice=None;self.rush_room_vote=None
    self.refresh_pending=False
    self.venue_loader=None;self.venue_vote=None
    self.rules=PUBLIC;self.bank=Bank();self.position_model=None;self.repeat_index=None
    self.audit={};self.receipt=None;self.endStart=None
    self.receipt_tracker=FinalValue();self.net_patch=None;self.leave_at=None;self.animated=False
    self.countup_value=None;self.countup_change=None
    self.inventory=Inventory();self.collection=Collection();self.initiator=None;self.last_initiator=None
    self.rush_frames=[];self.rush_awards=[]
    self.lot=Lot()
    self.paid_seen=False;self.user_zero=False;self.bid_fee=None;self.fee_floor=0;self.previous_fee=None
    self.gift_vote={};self.gift_locked={};self.next_extra_gift=0.
    self.last_verified=None
    self.received={};self.public_key=None;self.book=Receipts();self.reset_vote=None
    self.remielle=None
    self.rivals=[None]*3;self.faces_prev=None
    self.opening_at=None
    self.final_seen=False
    self.sold=False
    self.history=history_panel.History()
    self.bias=(0,0.);self.room_values=();self.opponents=None
    self.role='auto';self.manual=None
    self.role_evidence=RoleEvidence()
    self.rush_vote=None;self.rush_confirmed=None;self.own_rush_round=None
    self.hourly_rate=None
    self.rates=Continuation().before('');self.sync_reach()
    self.memo={};self.hero=None
    self.numeric=NumericEvidence();self.facts={}
    self.menu_z_seen=False
    self.offer_mode=os.getenv("AUCTION_OFFER_PRESENCE","menu")
    self.room=False;self.started=False;self.done=False;self.lastRound=0;self.phase=None;self.endVotes=0;self.spent=None

 def _clear_grid(self):
    if hasattr(self,"clue_preview"):self.clue_preview.key=None
    self.stable_tiles=[]
    self.box=None
    self.bid_preview=None
    self.menu_advice=MenuAdvice()
    self.menu_clock=None
    self.last_menu=self.late_picture=self.late_grid=None
    self.transition_until=self.continuation_scope=self.suspended_grid=None
    self.grid_sample=None
    self.bid_proof=None
    self.view_key=None
    self.refiner.reset()
    self.support.cancel()
    self.preview_cache=None;self.previous_quote=None;self.support.previous=None
    self.price_axis=PriceAxis(self.venue or PUBLIC.name)
    self.grid_backend=None
    self.grid_input=None
    self.frames=Frames();self.board_state=BoardState()
    self.pictures=PictureReview();self.board_request=None
    self.identity=Identity()
    self.rush_cache=None
    self.recheck=None
    self.pub=None;self.view=None;self.last_full=None
    self.category_votes=None
    self.rush_key=None;self.rush_result=None;self.button=None
    self.rush_rescore=[];self.rush_source=None;self.rush_option=None
    self.top_pending=None;self.top_mark=None;self.extrema={}
    self.disclosures=SkillReveals();clear_inferred(self);self.complete=CompleteReveals();self.reveal_grid=None
    self.generic=StableObjects();self.clue=None;self.phase_base=[];self.epoch=None
    self.final_grid=None;self.final_snapshot=None
    self.final_evidence=None;self.final_observations={}
    self.cover_cache=None
    self.last_bid_cap=None
    self.edge_state=None
    self.feedback=Feedback()
    self.duplicates=set()
    self.failed_evidence=None;self.key=None;self.last_ref=None;self.ref=None;self.current=[];self.issue=None
    self.grid_disputed=False
    self.skill=ProgressiveGrades();self.guard=self.board_state.guard
    self.lastkey=None;self.n=0
    self.lastBoard=None
    self.p=None;self.tiles=[]

 def refresh_grid(self):
    # Keep the match, payments, receipts and bidding history. Cancel work
    # before rebuilding even if the next observation has the same key.
    if self.stream:self.stream.invalidate()
    self._clear_grid()
    self.disclosures.listed.update(self.history.skills)
    self.refresh_pending=True
    self.numeric.pending.clear()
    # A highest grade inferred from a footprint is not a numeric receipt.
    if self.received.get(8001,(None,))[0]=='derived' and not any(
            e.get('id')==8001 and 'amount' in e for e in self.book.entries.values()):
        self.received.pop(8001)
        self.facts.pop(8001,None)

 def select_free_room(self,name):
    if (self.free_seen and not self.room and not self.done and not self.collection.conflict
        and name in VENUES and self.phase in ('buy','pub','lot')):
        self.free_choice=name

 def free_room(self,im,r):
    # Free prices carry no venue information. Round 2/3 has a separate,
    # fixed rush fee. Check both crops, the label and consecutive frames.
    detected=None
    if r in (2,3):
        words=self.ocr(im,[(288,438,355,462),(290,438,353,463),(390,437,477,465)])
        a,b,title=words
        if (min(w[1] for w in words)>=.8 and '提前竞拍' in title[0].replace(' ','')
            and money(a)==money(b)):
            detected=next((v.name for v in VENUES.values()
                       if money(a)==(v.rush_second if r==2 else v.rush_third)),None)
    vote=(r,detected) if detected else None
    stable=vote and vote==self.rush_room_vote
    self.rush_room_vote=vote
    if detected and not stable:return wait('正在复核提前竞拍费用')
    if self.room:
        if detected and detected!=self.venue:
            self.collection.conflict=True
            self.room=False;self.venue=None;self.p=None;self.view=None;self.pub=None
            self.refiner.reset()
            return out('stop','场次冲突','抢拍费与选择不符，暂停建议')
        if detected:self.free_choice=None
        return
    name=detected or self.free_choice
    if not name:return
    self.audit['freeVenueSource']='rush' if detected else 'selected'
    return self.bind_room(VENUES[name])

 def check_venue(self,source,number):
    """Bind once per round log. An inconsistent room is never relabelled."""
    if self.collection.conflict:return out('stop','场次冲突','本局只记录')
    rules=(BY_BUY if source=='buy' else BY_STEP).get(number)
    token=(source,number)
    repeated=self.venue_vote==token
    self.venue_vote=token
    if not rules or (self.venue and self.venue!=rules.name):
        if repeated and rules:
            self.collection.conflict=True
            self.room=False;self.venue=None;self.p=None;self.view=None;self.pub=None
            self.refiner.reset()
        return out('stop','场次不匹配','档位或卡价冲突，暂停建议。本局不切换场次。')
    if self.venue==rules.name:return
    if not repeated:
        return wait(f'正在复核{rules.name}')
    return self.bind_room(rules)

 def bind_room(self,rules):
    if self.bank.room!=rules.name:self.bank=Bank(room=rules.name)
    if self.venue_loader:
        if self.venue_loader(self,rules) is False:
            return wait("正在准备本场估值")
    else:
        from decision.opponents import Ledger
        self.opponents=Ledger(rules).before('')
        self.rates=Continuation().before('',rules.name)
        self.sync_reach()
    from valuation.bank import ProposalCache
    self.bank.proposal_cache=ProposalCache()
    self.rules=rules;self.room=True;self.venue=rules.name
    self.price_axis=PriceAxis(rules.name)
    self.collection.venue=rules.name
    self.collection.low=rules==PUBLIC
    self.failed_evidence=None;self.key=None;self.p=None;self.refiner.reset()
 def options(self,role,reach):
    if role in ('auto','general','miyabi') and self.role!=role:
        self.role_evidence=RoleEvidence()
        self.preview_cache=None;self.previous_quote=None;self.support.previous=None
        self.bid_preview=None
        self.final_seen=False;self.final_grid=None;self.final_snapshot=None
        self.final_evidence=None;self.final_observations={}
        self.feedback=Feedback()
        self.pub=None;self.view=None;self.last_full=None
        self.top_pending=None;self.top_mark=None;self.extrema={}
        self.disclosures=SkillReveals();clear_inferred(self);self.complete=CompleteReveals();self.reveal_grid=None
        self.generic=StableObjects();self.clue=None;self.epoch=None
        self.recheck=None;self.category_votes=None;self.failed_evidence=None;self.key=None;self.refiner.reset()
        self.frames=Frames();self.board_state=BoardState()
        self.grid_disputed=False;self.role=role;self.hero=None;self.lastkey=None;self.lastBoard=None;self.skill=ProgressiveGrades();self.guard=self.board_state.guard;self.p=None
    self.manual=int(reach)/100 if reach in ('50','80','95') else None
    self.sync_reach()
 @property
 def rush_round(self):
    # rush_confirmed is an opponent marker used to reject private history.
    # A local marker changes the horizon, never the ownership of a gift.
    return self.own_rush_round or (self.rush_confirmed and self.rush_confirmed[0])

 def sync_reach(self):
    self.reach,self.transitions=describe(self.rates,self.rivals,self.manual)
    r=self.rush_round
    if r:
        self.reach=tuple(0. if i>=r else p for i,p in enumerate(self.reach,1))
        self.transitions.update(p23=self.reach[1],p34=self.reach[2],both=0.,finalRound=r)
        if self.own_rush_round:self.transitions["ownRush"]=True
        else:self.transitions["confirmedRush"]=self.rush_confirmed[1]

 def observe_rush(self, im, r):
    if self.rush_round and r>self.rush_round:
        self.rush_confirmed=self.own_rush_round=None
    if r in (2,3) and self.room and not self.rush_round:
        seat = opener(im)
        fee=self.rules.rush_second if r==2 else self.rules.rush_third
        own=seat==1 and (self.audit.get("spent") or 0)>=fee
        vote = (r,seat) if own or seat in (2,3,4) else None
        if vote and self.rush_vote==vote:
            if own:self.own_rush_round=r
            else:self.rush_confirmed=vote
        self.rush_vote=vote
    else:
        self.rush_vote=None
    self.sync_reach()
    if self.own_rush_round:
        self.audit["ownRush"]=True
    elif self.rush_confirmed:
        self.audit["confirmedRush"]=self.rush_confirmed[1]
 def confirm(self,key):
    self.n=self.n+1 if key==self.lastkey else 1;self.lastkey=key
    return self.n>=2
 def stage(self,im):
    phase=screen.stage(im,self.m,self.receipt_titles)
    if phase!='settle' and self.started and self.room and history_panel.mode(im):
        return 'history'
    return phase

 def ocr(self,im,boxes):
    start=perf_counter()
    cpu=thread_time()
    stats=self.audit.setdefault("ocr_counts",{}) if self.phase in ("buy","lot","gift","pub","idle") and boxes else None
    result=screen.read_regions(im,boxes,self.phase,self.memo,self.engine,stats)
    self.recognition_cpu=getattr(self,'recognition_cpu',0.)+thread_time()-cpu
    elapsed=perf_counter()-start
    if hasattr(self,'timing'):self.timing[0]+=elapsed
    if stats is not None and elapsed>=.05 and elapsed*1000>stats.get('peakMs',0):
        stats.update(peakMs=round(elapsed*1000),peakBox=boxes[0],peakRegions=len(boxes),
                     peakThreadMs=round((thread_time()-cpu)*1000))
    return result

 def expense(self,im,word):
    v=screen.read_expense(im,word,paid_seen=self.paid_seen,phase=self.phase,
        user_zero=self.user_zero,read=self.ocr,audit=self.audit,maximum=self.rules.max_spent)
    if self.phase=='bid' and v is not None:
        # A final-auction fee cannot change after two consistent reads.
        # Never turn a rejected OCR value into permission to bid.
        if v%100 or (self.bid_fee is not None and v!=self.bid_fee):
            self.audit.update(fee_source='conflict',fee_rejected=v)
            return None
        if self.room and v>0 and v==self.previous_fee and v>=self.fee_floor:
            self.bid_fee=v
    if v:
        self.paid_seen=True
        self.user_zero=False
    if v is not None and v<self.fee_floor:
        self.audit.update(fee_source='decreased',fee_rejected=v)
        v=None
    if v is not None and v==self.previous_fee and self.room:
        self.fee_floor=max(self.fee_floor,v)
    self.previous_fee=v
    return v
 def read_board(self,im):
    # Reuse only the detector output for an identical board. Never cache
    # the votes, phase logic, item confirmation or live prices.
    if self.stream:
        from copy import deepcopy
        region=im[104:406,117:479]
        key=(self.epoch,self.hero,self.clue,self.venue)
        prev=self.grid_sample
        if prev and prev[0]==key and np.array_equal(region,prev[1]):
            marks=deepcopy(prev[2])
            self.audit['grid_reused']=True
        else:
            marks=board([im])
            self.grid_sample=(key,region.copy(),deepcopy(marks))
    else:
        marks=board([im])
    if hasattr(marks,'engine'):
        self.grid_backend=marks.engine
        self.audit['grid_engine']=marks.engine
        self.audit['grid_runtime']=grid_decoder.status()['runtime']
    return marks
 def prepare(self,im,r,detected=None):
    ref=reference(self.ocr(im,[(199,74,397,96)])[0])
    now=time.monotonic()
    # Record only decoded inputs that come from outside the board. A replay
    # will reconstruct the *visual* state from the ordered, lossless crops.
    self.grid_input=dict(r=r,detected=detected,ref=ref,now=now,role=self.role,
        room=self.room,previous=self.lastRound,hero=self.hero,estimated=self.p is not None,
        cache=self.final_grid is not None,spent=self.audit.get('spent'),
        offers=[{k:t[k] for k in ('given','source','id') if k in t} for t in self.audit.get('offers',[])],
        book=list(self.book.entries),facts=dict(self.facts))
    if self.refresh_pending:
        self.grid_input['refresh']=True
        self.audit['grid_refresh']=True
        self.refresh_pending=False
    cpu=thread_time()
    self.diagnostic_stage="grid"
    self._prepare_grid(im,r,detected,ref,now)
    self.diagnostic_stage="read"
    self.recognition_cpu=getattr(self,'recognition_cpu',0.)+thread_time()-cpu
    if hasattr(self,'timing'):self.timing[1]+=time.monotonic()-now
    from grid_archive import observed
    self.grid_input['result']=observed(self)

 def _prepare_grid(self,im,r,detected,ref,now):
    self.reveal_grid=None
    self.ref=ref if ref==self.last_ref else None;self.last_ref=ref
    role=2 if self.role=='miyabi' else (None if self.role=='general' else detected)
    if self.role=='auto':
        role=self.role_evidence.resolve(self.hero,role,self.audit)
    if role==2 and self.hero!=2:self.last_view=None
    if self.audit.get('roleCorrection'):self.invalidate_advice()
    if role:self.hero=role
    self.issue=None
    epoch=(self.phase,r)
    if self.hero==2:
        eligible=(self.room and r and self.phase in ('buy','pub','lot','gift','bid')
                  and not self.grid_disputed and not self.audit.get('value_conflict'))
        self.skill.begin_frame(epoch,now,im[105:405,118:478] if eligible else None)
    if self.epoch!=epoch:
        # A late result may still be painted on the next menu.
        # Carry only a pending category verification, never a new clue.
        if self.category_votes and self.epoch and self.clue:
            votes=self.category_votes
            if (*self.epoch,self.clue) in self.book.entries and len(votes.locked)<votes.expected:
                self.recheck=(self.epoch,self.clue,votes,now+3.0)
        self.epoch=epoch
        # A previous picture's identified category may only exist in the
        # identity layer, not on the geometry tracker's bare rectangles.
        self.phase_base=self.identity.apply(self.skill.confirmed if self.hero==2 else self.generic.confirmed)[0]
        self.clue=None;self.category_votes=None;self.top_pending=None
    offers=self.audit.get('offers',[])
    if self.hero in (7,11) and epoch==('buy',1):
        offers=self.book.active_purchase(offers)
    for card in offers:
        k=card.get('id')
        if k==16005 and card.get('pending') and not self.grid_disputed and self.top_pending is None:
            # The point can appear while the auction receipt is still pending.
            self.top_pending=list(self.skill.confirmed if self.hero==2 else self.generic.confirmed)
        if not card['given'] or card.get('source',self.phase)!=self.phase:continue
        if k in CARDS and CARDS[k]['f'] in (2,3,5,7,14,15,16):
            # The skill may finish several seconds after the buy menu
            # opened. Compare the receipt with the board immediately
            # BEFORE this card, not the empty board at phase entry.
            if self.clue!=k and self.phase in ('buy','lot') and not self.grid_disputed:
                self.category_votes=None
                before=self.skill.confirmed if self.hero==2 else self.generic.confirmed
                if before:
                    self.phase_base=self.identity.apply(before)[0]
                    self.audit['before_reveal']=len(self.phase_base)
            if k==16005 and self.top_pending is not None:
                self.phase_base=self.top_pending
            if self.clue!=k:
                self.outline_at=now
            self.clue=k
            if 2500<k<2700:break
    if (self.phase=="buy" and self.clue and CARDS[self.clue]["f"] in (3,7)
            and now-getattr(self,"outline_at",0)<1.5):
        self.audit["outline_pending"]=self.clue
    if self.recheck and (now>self.recheck[3] or self.clue or self.phase=='bid'):
        self.recheck=None
    full_item=self.clue in (2601,2001,14002,15003,16001)
    # A full picker is not a measurement, even when the same icons stay
    # on its toolbar for many frames. Do not feed it to ANY tracker.
    if self.room and picker_open(im[105:405,118:478]):
        self.audit['picker_open']=True
        # Keep the clean pre-overlay pixels to compare on dismissal.
        # An unverified occlusion still forces a fresh board measurement.
        if self.phase!='bid' or not self.bid_proof:self.final_grid=None
        self.board_state.pulse.ref=None
        self.current=list(self.skill.confirmed if self.hero==2 else self.generic.confirmed)
        # A picker covers the grid, not a new phase. Keep confirmed IDs
        # and price marks only when all visible geometry still matches.
        if self.key and self.current and not self.grid_disputed:
            from journal import board_view
            if board_view(self.current)==board_view(self.tiles):
                self.current=list(self.tiles)
        if not self.current or self.grid_disputed or (self.hero==2 and self.skill.closed!='CBA'[:r]):
            self.issue='表情面板遮挡，收起后自动补读'
        return
    if self.hero==2 and r:
        if (r==1 and self.phase=='buy' and not self.skill.confirmed
            and opening_badge(im[105:405,118:478])):
            self.audit['opening_badge']=True
            self.current=[];self.p=None;self.issue='等左上角玩家标记移开'
            return
        if (r==1 and self.phase=='buy' and self.audit.get('spent')==0 and
            not any(c['given'] for c in self.audit.get('offers',()))):
            self.guard.from_start=True
        if self.guard.entering(self.phase,r,detected==2,now):
            self.audit['skill_transition']=r
            self.current=[];self.p=None;self.issue='等候本轮技能揭示完成'
            return
    if (self.clue and CARDS[self.clue]['f']==2 and CARDS[self.clue]['args'][0]==5
        and self.phase_base and (self.hero!=2 or self.skill.closed=='CBA'[:r])):
        # A pure category clue cannot alter prior geometry. Read each known
        # item's centre even when the cell classifier loses its border.
        from vision import category
        if self.category_votes is None:
            self.category_votes=CategoryVotes(self.phase_base,CARDS[self.clue]['args'][1])
        votes=self.category_votes
        if len(votes.locked)<votes.expected:
            try:marks=[t for t in self.read_board(im) if t.get('c')]
            except ValueError:marks=[]
            for t in self.phase_base:
                if t.get('c') or t.get('region'):continue
                glyph=category(im,t)
                if glyph:marks.append(dict(t,c=glyph))
            self.audit['category_candidates']=marks
            self.current=votes.observe(marks)
            tracker=self.skill.objects if self.hero==2 else self.generic
            tracker.confirmed=self.current;tracker.pending=None
            if self.hero==2:
                self.skill.confirmed=self.current;self.skill.revision=None
        self.audit['category_count']=len(votes.locked)
        return
    # Only reuse the confirmed geometry for the same observation. Live
    # auctions still read the wallet, badge, price and attempts every time.
    grid=im[105:405,118:478]
    key=self.phase,r,self.hero,self.clue,tuple(self.book.entries),self.room
    pulse=(self.clue and self.room and self.phase in LABEL
           and (*epoch,self.clue) in self.book.entries
           and CARDS[self.clue]['f']!=8 and not self.grid_disputed
           and not self.recheck)
    pulse_key=(key,tuple(sorted(self.facts.items())),self.ref)
    reliable=bool(self.current and self.room and not self.grid_disputed
                  and (self.hero!=2 or self.skill.closed=='CBA'[:r]))
    if ART and self.room and picture_count(self.clue):
        self.pictures.capture((*epoch,self.clue),grid,now)
    if self.board_state.occlusion(grid,pulse_key,now,revealed=pulse and self.p is not None,
                                  reliable=reliable,audit=self.audit):
        return
    if self.hero==2 and self.board_state.stickers.covered:
        self.skill.frame=None
    scan=GridScan(phase=self.phase,hero=self.hero,previous_round=self.lastRound,
        room=self.room,clue=self.clue,epoch=self.epoch,ref=self.ref,facts=self.facts,
        receipts=tuple(self.book.entries),read_board=self.read_board,identity=self.identity,
        frames=self.frames,flashes=self.board_state,skill=self.skill,guard=self.guard,
        generic=self.generic,has_estimate=self.p is not None,audit=self.audit,
        cached_grid=self.final_grid,current=self.current,grid_disputed=self.grid_disputed)
    scan.observe(im,r,now,full_item)
    self.reveal_grid=scan.receipt_grid
    self.current,self.skill,self.issue=scan.current,scan.skill,scan.issue
    self.final_grid,self.grid_disputed=scan.cached_grid,scan.grid_disputed
    if self.recheck and self.current and not self.issue and not self.grid_disputed:
        old,clue,votes,_=self.recheck
        try:marks=[t for t in self.read_board(im) if t.get('c')]
        except ValueError:marks=[]
        for t in self.current:
            if not t.get('w') or t.get('region') or t.get('c'):continue
            glyph=cards.category(im,t)
            if glyph:marks.append(dict(t,c=glyph))
        merged,count=votes.recheck(self.current,marks)
        if count:
            self.current=merged
            tracker=self.skill.objects if self.hero==2 else self.generic
            tracker.confirmed=merged;tracker.pending=None
            if self.hero==2:self.skill.confirmed=merged
            self.audit['late_category']=dict(source=old,clue=clue,count=count)
        entry=self.book.entries.get((*old,clue))
        if entry is not None:
            entry['count']=max(entry.get('count',0),votes.confirmed_count(self.current))
            entry['marks']=[dict(x=x,y=y,c=c) for (x,y),c in votes.locked.items()]
        if votes.confirmed_count(self.current)>=votes.expected:self.recheck=None
    if scan.invalidate:suspend_grid(self)
    if scan.discard_advice:
        self.view=None;self.pub=None;self.last_full=None;self.stable_tiles=[]
        self.rush_key=None;self.button=None
    verified=bool(self.current and not self.issue and not self.grid_disputed and not any(
        self.audit.get(k) for k in ('unstable_grid','verified_subset','deferred_marks','unverified_rare')))
    # A purchased full picture may reveal the outline before its name.
    # Keep a separate receipt record even after phase_base rolls over.
    receipt=(*epoch,self.clue)
    marks=[]
    expected=picture_count(self.clue)
    if verified and self.room and expected and receipt in self.book.entries:
        entry=self.book.entries[receipt]
        marks=outline_marks(self.phase_base,self.current,expected)
        if marks and len(marks)>=len(entry.get('pictureMarks',())):
            entry['pictureMarks']=marks
            entry['count']=len(marks)
        elif self.clue==15003 and not marks and not entry.get('pictureMarks'):
            marks=largest_targets(self.current)
    if ART and verified and self.room:
        full=receipt in self.book.entries and self.clue in CARDS and CARDS[self.clue]['args'][0]==4
        # Awarded cards of any type can reveal two extra icons for this role.
        if self.hero==6 and self.phase in ('lot','bid') and any(
                ph=='lot' and rd==r for ph,rd,_ in self.book.entries):
            full=True
        visible=displayed_pictures(self.current,self.identity,self.audit.get('offers',()),
                                   self.phase,full,self.audit,largest_skill=self.hero==4)
        if visible:
            known={locate(t) for t in marks}
            marks=marks+[t for t in visible if locate(t) not in known]
    if ART and verified and self.room and (marks or self.pictures.receipt):
        self.pictures.observe(self.identity,grid,now,self.current,receipt,marks,self.audit)
    items=self.reveal_info(self.current).get('reveal',{}).get('items',[]) if pulse and verified else ()
    if (pulse and verified and CARDS[self.clue]['f']==2 and CARDS[self.clue]['args'][0] in (6,7)
            and self.phase_base and (self.hero!=2 or self.skill.closed=='CBA'[:r])):
        missing=CARDS[self.clue]['args'][1]-len(items)
        if missing>0 and len(self.book.entries[receipt].get('marks',()))<=len(items):
            reviewed=self.board_state.review_categories(im,receipt,self.phase_base,self.current,
                missing,now,cards.category,self.audit,require_grade=CARDS[self.clue]['args'][0]==7)
            if reviewed is not self.current:
                self.current=reviewed
                tracker=self.skill.objects if self.hero==2 else self.generic
                tracker.confirmed=reviewed;tracker.pending=None
                if self.hero==2:self.skill.confirmed=reviewed;self.skill.revision=None
                items=self.reveal_info(reviewed)['reveal']['items']
    if verified and self.phase=='gift' and len(self.gift_locked)>1:
        self.gift_marks(self.current)
    elif items and receipt in self.book.entries and CARDS[self.clue]['f']!=8:
        # Record what the grid actually revealed before pricing finishes.
        # Feedback checks these fields against the priced tiles later.
        entry=self.book.entries[receipt]
        expected=CARDS[self.clue]['args'][1] if CARDS[self.clue]['f']==2 else None
        if (not entry.get('pictureMarks') and (not expected or len(items)<=expected)
                and len(items)>len(entry.get('marks',()))):
            entry['marks']=[{k:t[k] for k in ('x','y','w','h','q','c') if t.get(k) is not None}
                            for t in items]
            entry['count']=len(items)
    if items and CARDS[self.clue]['f']==7:
        # The game animates ALL outlines of this category, even ones
        # already revealed in an earlier round. The receipt still counts
        # only newly learned fields.
        cat=CATS[CARDS[self.clue]['args'][1]-1]
        items=[t for t in self.current if t.get('c')==cat and t.get('w') and not t.get('region')]
    if verified:self.finish_picture(now)
    self.board_state.commit(grid,pulse_key,now,items,verified)

 def gift_marks(self,tiles):
    # Private receipts share a pre-gift board. The selected animation is
    # only one of them. Attribute an exact, non-overlapping group to each.
    claims={}
    for key in self.book.entries:
        k=key[2]
        if key[:2]!=self.epoch or CARDS[k]['f']==8:continue
        reveal=self.reveal_info(tiles,k).get('reveal',{})
        items=reveal.get('items')
        if items and (reveal.get('expected') is None or len(items)==reveal['expected']):
            claims[key]=items
    for key,items in claims.items():
        if any(tile_mask(t)&tile_mask(other) for t in items
               for alt,group in claims.items() if alt!=key for other in group):continue
        self.book.entries[key].update(count=len(items),marks=[
            {f:t[f] for f in ('x','y','w','h','q','c') if t.get(f) is not None} for t in items])

 def reveal_info(self,tiles,k=None):
    rare=[];revealed=[]
    if k is None:k=self.clue
    if k:
        op,expected=(CARDS[k]['args']+[None])[:2]
        fields=['w' if f=='s' else f for f in reveal_fields(k) if f!='p']
        if CARDS[k]['f'] in (3,5,7):expected=None
    for t in tiles:
        if t.get('region'):continue
        if t.get('q') in ('S','Z'):
            rare.append(t)
        if not k or not fields or not all(t.get(f) for f in fields):continue
        if CARDS[k]['f']==3:
            # A grade card highlights previously known outlines too. Count
            # all read shapes of that grade, without inferring completeness.
            if t.get('h') and not t.get('dashed') and t.get('q')==GRADES[CARDS[k]['args'][1]-1]:revealed.append(t)
            continue
        if CARDS[k]['f']==7 and t.get('c')!=CATS[CARDS[k]['args'][1]-1]:continue
        prev=next((old for old in self.phase_base if tile_mask(old)&tile_mask(t)),None)
        new_icon=op==4 and 'itemId' in t and prev and 'itemId' not in prev
        if not prev or any(not prev.get(f) for f in fields) or new_icon:revealed.append(t)
    # Artwork from the hero may acquire an ID after the public reveal.
    # Only count the verified receipt footprints, not unrelated late IDs.
    if picture_count(k) and self.epoch:
        entry=self.book.entries.get((*self.epoch,k),{})
        marks=entry.get("pictureMarks")
        if marks and len(marks)==picture_count(k):
            boxes={(locate(t),t.get("q")) for t in marks}
            revealed=[t for t in revealed if t.get("w") and (locate(t),t.get("q")) in boxes]
        elif len(revealed)>picture_count(k):
            revealed=[]
    if k and CARDS[k]["f"]==2 and len(revealed)>expected:
        # Concurrent skill and public reveals may add different fields.
        # Attribute only a unique exact set, never the first N objects.
        exact=[]
        for t in revealed:
            prev=next((old for old in self.phase_base if tile_mask(old)&tile_mask(t)),{})
            new={f for f in ("w","q","c") if t.get(f) and not prev.get(f)}
            if new==set(fields):exact.append(t)
        revealed=exact if len(exact)==expected else []
    data={'rare':rare} if rare else {}
    if k and fields:
        data['reveal']=dict(id=k,expected=expected,items=revealed)
    return data
 def marked_top(self,tiles):
    # Receipt and board must independently agree. Never guess which old
    # category was highlighted if no new category became visible.
    if self.issue or self.grid_disputed or any(self.audit.get(k) for k in
            ('verified_subset','unstable_grid','unverified_rare','deferred_marks','picker_open')):
        return tiles
    if self.epoch and self.epoch[0]==self.phase:
        for key,entry in self.book.entries.items():
            k=key[2]
            if key[:2]!=self.epoch or key in self.extrema:continue
            axis={14:'q',15:'a',16:'v'}.get(CARDS.get(k,{}).get('f'))
            if not axis:continue
            if self.phase=='gift' and len(self.gift_locked)>1:
                new=entry.get('marks',[])
            elif k==self.clue:
                new=self.reveal_info(tiles,k)['reveal']['items']
            else:continue
            if len(new)!=1:continue
            t=new[0]
            if t.get('dashed') or t.get('region'):continue
            if axis=='q' and t.get('q') and any(
                    u.get('q') and GRADES.index(u['q'])>GRADES.index(t['q']) for u in tiles):
                continue
            self.extrema[key]=(axis,dict(t))
            entry['count']=1
            if k==16005:self.top_mark=(t['x'],t['y'],t['c'])
    if not self.extrema:return tiles
    result=list(tiles)
    for axis,mark in self.extrema.values():
        cell=12*mark['y']+mark['x']
        owners=[i for i,t in enumerate(result) if not t.get('region') and (t['x'],t['y'])==(mark['x'],mark['y'])]
        if len(owners)!=1:continue
        i=owners[0];t=result[i]
        if mark.get('w') and locate(t)!=locate(mark):continue
        if any(mark.get(f) and mark[f]!=t.get(f) for f in ('q','c')):continue
        axes=t.get('topAxes','v' if 'topCell' in t else '')
        result[i]=dict(t,topCell=t.get('topCell',cell),topAxes=''.join(sorted(set(axes+axis))))
        if axis=='v':self.audit['top_price_mark']=mark
    return result
 def observe_selection(self,tiles,rd=None):
    # Replayed dark frames and stale captures must not certify a role reveal.
    return self.disclosures.observe(
        self.hero,rd or self.audit.get('round') or self.lastRound,self.phase,tiles,self.book.entries,
        reliable=self.room and not self.issue and not self.grid_disputed and not any(
            self.audit.get(k) for k in ('verified_subset','unstable_grid','unverified_rare','deferred_marks','picker_open')),
        fresh='candidate_grid' in self.audit,raw=self.audit.get('candidate_grid'),
        purchased=bool(self.clue or any(c.get('given') for c in self.audit.get('offers',()))))
 def compiled_facts(self):
    return canonical_facts(self.facts,self.tiles,self.key[0] if self.key else "",
                           Evidence.reveal_from_key(self.key or ()))
 def bid_scope(self):
    return (self.venue,self.hero,self.lastRound,self.epoch,tuple(self.book.entries),self.key)
 def covered_bid(self):
    # Never certify a new observation behind a picker. A prior clean bid
    # can only be reused if BOTH geometry and all nonvisual inputs match.
    if (not self.room or self.collection.conflict or self.grid_disputed or self.issue
        or not self.key or not self.p or not self.current or self.current!=self.tiles
        or self.bid_proof!=self.bid_scope()
        or self.key[2]!=self.compiled_facts()
        or (self.hero==2 and self.skill.closed!=self.key[0])):
        return False
    return True
 def update(self,im):
    started=perf_counter()
    try:return self._update_value(im)
    finally:
        elapsed=round(1000*(perf_counter()-started))
        self.audit['valuationCallMs']=self.audit.get('valuationCallMs',0)+elapsed

 def _update_value(self,im):
    self.diagnostic_stage="valuation"
    closed=''
    if self.hero==2:
        tiles=self.current
        if not self.issue:closed=self.skill.closed
    else:
        tiles=self.current
    identified=[]
    covered=self.phase=='bid' and self.audit.get('picker_open')
    if covered and not self.covered_bid():
        self.final_grid=None
        self.issue=self.issue or '表情面板遮挡，收起后自动补读'
    # A tentative grid can still contain the old contours but lack their
    # verified IDs. Do not compile that partial frame into a different key.
    if (self.issue and self.audit.get("unstable_grid") and self.tiles
            and not self.grid_disputed and self.key):
        suspend_grid(self)
        self.bid_proof=self.final_snapshot=None
        self.audit['grid_suspended']=True
        return valuation_view(None,[],hero=self.hero,phase=self.phase,facts=self.facts,
            spent=self.spent,reference=self.ref,closed='',identified=[],
            unverified_rare=False,reveals={})
    if self.issue and (self.audit.get('picker_open') or
            (not tiles and self.tiles and not self.grid_disputed and
             (self.audit.get('unstable_grid') or self.audit.get('skill_transition')))):
        # Unreadable frames are not evidence for removing previous objects.
        # No decision is returned until a clean frame checks the key again.
        return valuation_view(None,tiles,hero=self.hero,phase=self.phase,facts=self.facts,
            spent=self.spent,reference=self.ref,closed='',identified=[],
            unverified_rare=False,reveals={})
    if self.room and tiles and not self.issue:
        tiles,identified=self.identity.apply(tiles)
    # A unique newly identified complete top-grade item reveals the grade
    # itself. Do not transfer this inference to a most-expensive-item card.
    if (self.clue in (14001,14002) and not self.issue and not self.grid_disputed
        and not any(self.audit.get(k) for k in ('verified_subset','unstable_grid','unverified_rare','deferred_marks'))
        and 8001 not in self.facts and self.phase_base):
        r=self.audit.get('round',self.lastRound)
        received=self.book.entries.get((self.phase,r,self.clue))
        new=self.reveal_info(tiles).get('reveal',{}).get('items',[])
        # A colourless silhouette alone cannot exclude S/Z. When the
        # same footprint was already a known A before an outline reveal,
        # the prior colour is evidence. Exclude simultaneous skill additions.
        if received and len(new)==1 and new[0].get('q') in tuple(GRADES):
            obj=new[0];grade=obj['q']
            prior=any(t.get('q')==grade and tile_mask(t)&tile_mask(obj) for t in self.phase_base)
            ambiguous=grade in closed and not prior and not (self.clue==14002 and obj.get('c'))
            if not ambiguous and all(GRADES.index(t['q'])<=GRADES.index(grade) for t in tiles if t.get('q')):
                self.record(8001,grade,('derived',r))
    tiles=self.marked_top(tiles)
    if self.phase in ("buy","pub","lot","gift","bid") and self.key and not self.issue:
        tiles=retain_tile_order(self.tiles,tiles)
    evidence=scene_live.capture_live(self,closed,tiles,covered)
    key=evidence.key
    if covered:
        if key!=self.key:
            self.final_grid=None
            self.issue='表情面板遮挡，收起后自动补读'
            return valuation_view(None,tiles,hero=self.hero,phase=self.phase,facts=self.facts,
                spent=self.spent,reference=self.ref,closed='',identified=[],
                unverified_rare=False,reveals={})
        self.audit['confirmed_bid_overlay']=True
    # The deterministic first pass only depends on the immutable input.
    # A background recovery still gets polled on every frame.
    if self.phase in ("buy","lot") and self.p and self.p.get("solver")=="integer-groups":
        # A bid witness gives no item probabilities for a newly opened menu.
        self.p=self.box=None
        self.refiner.reset()
    if (self.stream and self.phase in ("buy","lot") and self.audit.get("offers")
        and not self.issue and not self.reset_vote and not self.endVotes and not self.grid_disputed
        and not any(self.audit.get(k) for k in ("unstable_grid","deferred_marks","unverified_rare","value_conflict"))):
        from decision.menu import offer_rows
        self.clue_preview.update(self,evidence,offer_rows(self.audit["offers"]))
    if self.key!=key:
        self.suspended_grid=None
        self.board_request=None
        self.failed_evidence=None;self.support.cancel()
        # Retire old CPU work before the synchronous first pass competes
        # with it. Same-key transient occlusions still reuse their result.
        if self.refiner.key!=key:self.refiner.reset()
        if self.stream:self.stream.invalidate()
        self.box=None
        self.pub=self.view=None
    elif self.p is None and not self.issue and not self.grid_disputed:
        self.p=resume_grid(self,evidence) or self.refiner.restore(key)
        if self.p is not None:
            self.tiles=tiles
            self.audit['restored_estimate']=True
            self.rush_key=None
    if self.key!=key or (self.p is None and self.failed_evidence!=key):
        self.key=key;self.p=None;self.tiles=tiles
        if not self.issue:
            # Revalidate against this frame, including newly disclosed means.
            # Never put a single historical witness in the sampling pool.
            if (self.phase in ("buy","pub","lot","bid") and self.repeat_index
                    and not self.reset_vote and not self.endVotes and 8002 not in self.facts
                    and not self.audit.get("grid_suspended") and self.key[2]==self.compiled_facts()):
                hit=lookup(self,{})
                if hit and strong_match(hit):
                    info=valuation_view(None,tiles,hero=self.hero,phase=self.phase,facts=self.facts,
                        spent=self.spent,reference=self.ref,closed=closed,identified=identified,
                        unverified_rare=False,reveals={})
                    # final_view builds the bid distribution from a fresh lookup.
                    if self.phase!="bid":
                        mixed=blend(info,hit,None)
                        self.price_axis.remember(info,mixed)
                    self.audit["strongRepeat"]=True
                    return info
            async_mean=(self.stream and self.stream.safe(self) and self.stream.thread.is_alive()
                        and any(8500<=k<8600 for k in self.facts) and 8002 not in self.facts)
            # Offload the first purchase solve as well as later board changes.
            # A fresh mid-bid attachment still runs synchronously.
            async_board=(self.stream and self.phase in ('buy','pub','lot','idle','bid') and (self.last_full or self.phase=="buy")
                         and 8002 not in self.facts and self.stream.safe(self)
                         and self.stream.thread.is_alive() and not self.stream.error)
            if async_board and not async_mean:
                if self.board_request is None:self.board_request=time.monotonic()
                # Fall back to the original sparse-evidence recovery if the
                # workers cannot produce a supported visual estimate in time.
                async_board=self.phase=='bid' or time.monotonic()-self.board_request<3
            if async_mean or async_board:
                self.p=self.stream.first(self,evidence)
                if self.p is None:
                    self.audit["mean_pending" if async_mean else "board_pending"]=True
                    self.issue="均价已读，正在核对可行组合" if async_mean else "新格盘已读，正在计算货值"
                    self.view=self.pub=None
                    return valuation_view(None,tiles,hero=self.hero,phase=self.phase,facts=self.facts,
                        spent=self.spent,reference=self.ref,closed=closed,identified=identified,
                        unverified_rare=False,reveals={})
                if "pendingGrid" in self.p:
                    self.issue=self.p["pendingGrid"]
                    self.audit["search_exhausted"]=True
                    self.p=None
                elif "invalid" in self.p:
                    if self.p.get("exhausted"):
                        self.failed_evidence=key
                        self.audit["search_exhausted"]=True
                    self.issue=self.p["invalid"]
                    self.p=None
            else:
                try:
                    self.p=evidence.estimate(self.bank,self.room_values,self.opponents,
                            recover=self.phase=="bid" or self.opponents is None)
                    # A first pass with zero-footprint grades can miss all
                    # compatible layouts. Retry once before caching a failure.
                    if (not self.stream and not evidence.facts and not supported(self.p)
                            and set(closed).difference(t.get("q") for t in tiles)):
                        self.p=evidence.estimate(self.bank,self.room_values,self.opponents,samples=896)
                except SearchExhausted as error:
                    self.failed_evidence=key
                    self.issue=str(error)
                    self.audit["search_exhausted"]=True
                except ValueError as error:self.issue=str(error)
            if not self.issue and not supported(self.p):self.failed_evidence=key
            if not self.p:
                # A different set of contours invalidates the last quote
                # even when round and numeric clues have not changed.
                self.view=None;self.pub=None
    if self.stream or self.opponents is not None:self.p=self.refiner.poll(self,self.p,key,evidence.bias)
    if self.stream and not supported(self.p) and self.failed_evidence==key:
        recovered=self.stream.recover(self,evidence)
        if recovered:
            self.p=recovered
            self.refiner.reset()
            self.rush_key=None
    if supported(self.p):
        self.failed_evidence=None
    else:
        self.issue=self.issue or SPARSE
        self.p=None
    if self.p and tiles:
        self.last_full=self.p['floor']
        if not self.issue and not self.grid_disputed:
            self.support.remember((self.venue,key), self.p)
        if not self.issue:self.stable_tiles=list(tiles)
    if not covered:
        self.bid_proof=(self.bid_scope() if self.phase=='bid' and self.p and not self.issue
                        and self.room and not self.grid_disputed and not any(self.audit.get(k) for k in
                        ('verified_subset','unstable_grid','deferred_marks','unverified_rare')) else None)
    if self.phase=='bid':self.final_evidence=evidence
    self.box=self.stream.poll(self,evidence,self.p) if self.stream else None
    if self.box and self.phase=="bid" and self.box["progress"].get("reused"):
        self.box=None
    info=valuation_view(self.p,tiles,hero=self.hero,phase=self.phase,facts=self.facts,box=self.box,
        spent=self.spent,reference=self.ref,closed=closed,identified=identified,
        unverified_rare=self.audit.get('unverified_rare'),
        reveals=self.reveal_info(tiles) if tiles and not self.grid_disputed else {})
    if self.stream:
        if self.box:
            info.update(q=self.box["q"],hist=self.box["_hist"],progress=self.box["progress"])
            if self.box.get("streamPrior") and not info.get("priorInfo"):
                info["priorInfo"]=dict(n=self.box["streamPrior"],base=self.p["q"][2])
            for field in ("ess","layouts"):
                if field in self.box:info[field]=self.box[field]
        elif self.p and not self.p.get("cellPrice"):
            info["progress"]=dict(batches=0,stable=False)
    scene_live.record(self,evidence,info)
    self.price_axis.remember(info,self.box or self.p,(self.view,self.pub[2] if self.pub else None),
                             preview=None if self.phase=='bid' else self.price_preview)
    if 'regions' in info:self.audit['regions']=info['regions']
    if self.phase!='idle':
        self.continuation_scope=None
        if (self.stream and self.phase in ('buy','pub','lot','gift','bid') and self.p
            and not self.issue and not self.grid_disputed and self.stream.safe(self)
            and not self.audit.get('skill_transition') and not self.p.get('cellPrice')):
            self.continuation_scope=(self.venue,self.hero,self.lastRound,key)
    return info
 accept_amount=staticmethod(feasible)

 def invalidate_advice(self):
    # Keep the verified board, receipts and budget, but retire every quote
    # and in-flight estimate based on superseded evidence.
    self.p=self.box=self.pub=self.view=self.key=self.last_full=None
    self.rush_key=self.rush_result=self.rush_cache=self.board_request=self.failed_evidence=None
    self.final_grid=self.final_snapshot=self.final_evidence=self.bid_preview=self.bid_proof=None
    self.previous_quote=self.preview_cache=self.support.previous=self.continuation_scope=None
    self.view_key=self.suspended_grid=self.edge_state=self.last_bid_cap=None
    self.menu_advice=MenuAdvice()
    self.price_axis=PriceAxis(self.venue or PUBLIC.name)
    self.support.cancel()
    self.refiner.reset()
    if self.stream:self.stream.invalidate()

 def record(self,key,v,source=None,*,history=False):
    source=source or (self.phase,self.audit.get('round',self.lastRound))
    old=self.facts.get(key)
    owner=self.received.get(key,('',None))
    if not self.numeric.accept(key,v,source,old,owner,self.audit,history):return False
    if source[0] in ('buy','pub','gift','lot'):
        self.book.confirm(source,key,v)
    elif source[0]=='derived':
        self.audit['derived_highest']=v
    if old==v:
        if owner[0] in ('outline','derived') and source[0]!='derived':
            self.received[key]=source
            self.duplicates.add(key)
        return True
    if old is not None:
        self.duplicates.discard(key)
        for token,entry in self.book.entries.items():
            if token[2]==key and 'amount' in entry:
                entry['amount']=v
                self.feedback.signature.pop(token,None)
                self.feedback.rows.pop(token,None)
        self.history.confirmed={row for row in self.history.confirmed if row[1]!=key}
        if key in self.gift_locked:
            self.gift_locked[key]=(self.gift_locked[key][0],key,v)
        self.invalidate_advice()
    before=self.compiled_facts()
    self.facts[key]=v
    self.received[key]=source
    if self.compiled_facts()==before:
        self.duplicates.add(key)
    else:
        self.p=None
    return True
 def offer_values(self,r,offers):
    self.book.observe(self.phase,r,offers)
    for c in offers:
        if not c.get('source'):continue
        self.record(c['id'],c.get('amount'),(c['source'],c['sourceRound']))
        names=c.get("namedCategories")
        if names and c['id'] in (5001,5002):
            entry=self.book.entries.get((c['source'],c['sourceRound'],c['id']))
            if entry and entry.setdefault("namedCategories",names)==names:
                self.history.skills.update(names)
                self.disclosures.listed.update(names)
 def settlement(self,im):
    mark_value=tag(im,*self.receipt_markers)
    self.audit.update(winner_marker=mark_value,receipt_floor=self.last_full)
    triple=read_fields(self,im,RC,ocr)
    if not triple:return
    value,cost,net=triple
    return dict(value=value,cost=cost,winnerNet=net,won=True if mark_value>=5 else False if mark_value<=-23 else None)
 def rush_status(self,im,x):
    r=x.get('round')
    if self.rush_round and self.rush_round==r:
        self.button=None
        if self.own_rush_round:
            x['ownRush']=True
            x['rushWait']='本方已抢拍 · 本轮按最后一轮估值'
        else:
            x['confirmedRush']=self.rush_confirmed[1]
            x['rushWait']='已识别对手抢拍 · 本轮按最后一轮估值'
        return
    if x.get("repeatBox") or (self.p and self.p.get("cellPrice")):
        self.button=None
        return
    if (x.get('transition') or self.audit.get('recheck_board') or x.get('lotPending') or x.get('refining') or r not in (2,3) or self.phase not in ('buy','pub','lot') or not self.room
        or self.issue or not self.p or not x.get('q') or x['mode'] in ('wait','stop','done')
        or 'unstable_grid' in self.audit or self.audit.get('deferred_marks') or self.audit.get('unverified_rare')
        or self.audit.get('skill_transition') or self.audit.get('round')!=r):
        self.button=None
        return
    # Never issue a paid action using a scheduled price. Confirm the actual
    # fee with two crops and across distinct captures, including the wallet.
    bright=np.count_nonzero(im[442:461,401:466].min(2)>178)>120
    if not bright:
        self.button=None;self.audit['rush_state']='disabled';return
    words=self.ocr(im,[(288,438,355,462),(290,438,353,463),(390,437,477,465),(689,11,752,33)])
    now=observe_fee(words,bright,money,max(MAX_RUSH_READING,self.rules.rush_second))
    if now and now[0]!=(self.rules.rush_second if r==2 else self.rules.rush_third):
        self.button=None
        x['rushWait']='抢拍费与场次不符 · 不建议抢拍'
        return
    cost=self.audit.get('spent')
    tag=(r,self.phase,now,cost)
    previous=self.button;self.button=tag
    if not now or not now[1] or cost is None or not 0<=cost<=self.rules.max_spent or cost%100 or tag!=previous:
        self.audit['rush_state']='verifying'
        x['rushWait']='抢拍 · 核对费用和余额'
        return
    fee,cash=now
    self.audit['rush_fee']=fee
    if cash<fee+self.rules.start:
        x['rushWait']='抢拍 · 余额不足';return
    seen=True if 8 in self.rivals else (False if all(self.rivals) else None)
    late=self.remielle if self.remielle is not None else seen
    # If rushing now skips an offered card, retain its best estimated
    # net information value in the competing action.
    option=max([0]+[i['gain'] for i in x.get('cards',[]) if i.get('gain') is not None])
    # Do not count time already spent buying cards or waiting for public clues.
    rate=self.hourly_rate.for_phase(self.phase) if self.hourly_rate and self.rules==WEALTHY else None
    key=(self.key,tag,self.reach,late,rate)
    if key!=self.rush_key or self.rush_source is not self.p or option!=self.rush_option:
        start=perf_counter()
        if self.rush_key==key and self.rush_source is self.p and self.rush_rescore:
            self.rush_result=self.rush_rescore[0](option)
            self.audit['rushRescored']=True
        else:
            self.rush_rescore=[]
            self.rush_result=compare_rush(self.p,self.bank,r,fee,cost,cash,self.reach,late,
                                          card_option=option,rate=rate,rescore=self.rush_rescore)
        self.audit['rushMs']=round(1000*(perf_counter()-start))
        self.rush_key,self.rush_source,self.rush_option=key,self.p,option
    if not self.rush_result:
        x['rushWait']='抢拍 · 样本不足';return
    z=self.rush_result
    x['rush']=z
    if z['take']:
        x.pop('slot',None)
        x.pop('buyOptions',None)
        timing=z.get('hourly')
        reason=('单局差 '+coins(z['delta'])+' · 计时后 '+coins(timing['scoreDelta'])
                if timing else '模拟净增 '+coins(z['delta'])+' · 先不加购线索')
        x.update(mode='go',title='可考虑抢拍 · '+coins(fee),reason=reason)
 def read(self,im):
    self.recognition_cpu=0.
    self.timing=[0.,0.]
    begin=perf_counter()
    self.diagnostic_stage="read"
    raw=self._read(im)
    if (self.free_seen and not self.room and not self.collection.conflict
        and self.phase in ('buy','pub','lot') and not self.done):
        raw['freeRooms']=list(VENUES)
    self.diagnostic_stage="display"
    if self.audit.get("sale_banner"):return raw
    if self.phase=='history' and raw.get('mode')=='read':
        # The drawer covers the wallet, right edge and bidding controls.
        return raw
    # A partially faded banner can still classify as a menu. Only show
    # the current box, never revive an old action or read a new card here.
    if (self.phase in ('buy','pub','lot') and raw.get('mode')=='wait'
        and raw.get('reason') in ('尚未读稳轮次','正在等候线索卡片')
        and not self.audit.get('offers') and not self.audit.get('candidate_grid')):
        preview=self.continue_box()
        if preview:
            raw=self.transition_view(preview)
    if self.audit.get("ocr_counts"):
        self.audit["ocr_counts"]["ms"]=round(1000*self.timing[0])
    elapsed=perf_counter()-begin
    if elapsed>=.15:
        self.audit['slow_frame_ms']=dict(ocr=round(self.timing[0]*1000),
            grid=round(self.timing[1]*1000),read=round(elapsed*1000))
    if self.collection.conflict and raw.get('mode')!='done':
        return out('stop','场次冲突','本局停止建议，记录保留但不参与学习。')
    private_rows=raw.pop('_privateRows',None)
    view=raw if raw.get("transition") else self.explain(self.display(raw))
    if (not view.get('q') and self.issue==SPARSE
        and self.refiner.pending(self.key)):
        view.update(mode='read',title='正在补算货值',reason='线索已读取，正在增加可行摆法',refining=True)
    if self.venue:
        view.update(venue=self.venue,entryFee=self.rules.entry,bidStep=self.rules.increment)
    if raw.get('mode')=='stop':
        return view
    if self.grid_backend and self.phase in ('buy','pub','lot','bid'):
        view['gridModel']=self.grid_backend
        view['gridRuntime']=grid_decoder.status()['runtime']
        if self.audit.get('retained_sticker'):view['gridRetained']=True
    if self.phase=='bid' and self.initiator:
        seat=self.initiator
        skill_id=self.hero if seat==1 else self.rivals[seat-2]
        name=(ROLES.get(skill_id)or{}).get('name')
        view['initiator']=dict(seat=seat,hero=name,round=self.lastRound or None,source='portrait_button')
    if self.audit.get('deferred_marks') or self.audit.get('unstable_grid'):
        view['gridNote']='仅按已核对轮廓估算，冲突标记待确认'
    if self.audit.get('picker_open'):
        view.update(gridRetained=True,gridNote='表情面板遮挡 · 保留已确认格盘，收起后自动补读')
    if self.audit.get('verified_subset') and self.p and view.get('q'):
        known='/'.join(self.audit['verified_subset'])
        missing='/'.join(self.audit['incomplete_grades'])
        note=(missing+' 未读全' if missing else '局部分格待核' if self.audit.get('seam_gaps') else '局部颜色待核')+' · 沿用已确认 '+known
        view.update(gridNote=note,subsetNote=note)
    if self.room and (self.book.entries or self.history.confirmed or self.history.counts or self.history.graded or self.history.outlines) and self.phase in LABEL.keys()|{'bid'}:
        reveal=view.get('reveal')
        if reveal and self.phase in LABEL:
            entry=self.book.entries.get((self.phase,self.audit.get('round',self.lastRound),reveal['id']))
            if entry is not None and view.get('q') and not self.issue and not self.grid_disputed:
                entry['count']=max(entry.get('count',0),len(reveal['items']))
                # A picture can disclose the identity of a previously known
                # rectangle. Add it only after the icon was actually matched.
                self.book.complete_pictures(entry,reveal,picture_count(reveal['id']))
        view['receipts']=self.book.labels(txt,fact_value)+self.history.labels(self.book,txt,fact_value)
        if (self.received.get(8001) or ('',))[0]=='derived':
            view['receipts'].append('由最高品质线索推得上限  '+self.facts[8001]+' 级')
    if self.room and self.lastRound in (1,2,3):view['continuation']=self.transitions
    if self.room and self.phase in ('buy','pub','lot','bid') and not self.grid_disputed:
        # Only this match's committed observations. Provisional detections
        # and inferred S placements never appear as observed geometry.
        known=self.skill.confirmed if self.hero==2 else self.generic.confirmed
        if known and not view.get('uiBoard'):
            from journal import board_view
            view['uiBoard']=board_view(known)
            view['gridRetained']=True
    if self.phase=='bid':
        self.preview_bid(view, time.monotonic())
        if self.audit.get("mean_pending") and not self.grid_disputed:
            self.add_preview(view)
        self.price_axis.project(view,preview=False)
        return view
    self.rush_status(im,view)
    self.feedback.observe(self,view,fact_value)
    self.add_preview(view)
    if (private_rows and self.phase=='buy' and self.key and self.key==self.failed_evidence
        and self.key[2]==self.compiled_facts() and not self.grid_disputed
        and not self.reset_vote and not self.endVotes and not view.get('q')
        and not view.get('catalogueSupport',{}).get('conflict')
        and not any(self.audit.get(k) for k in ('unstable_grid','deferred_marks','value_conflict',
                    'skill_transition','unverified_rare','picker_open','disputed_rare'))):
        hint=information_hint(private_rows,self.rules.buy_price,self.facts,self.key[0],
                              {k for _,_,k in self.book.entries}.union(self.audit.get("complete_reveals", ())),self.tiles,
                              skip_highest=self.skip_highest_card())
        if hint:view.update(hint,mode='read',informationOnly=True)
    if (self.phase in ("buy","lot") and self.stream and self.venue==WEALTHY.name
        and self.audit.get("offers") and self.audit.get("spent") is not None
        and (not self.issue or self.audit.get("mean_pending")) and not self.grid_disputed
        and not self.endVotes and not self.reset_vote and not self.collection.conflict
        and not any(self.audit.get(k) for k in ("lot_lock","lot_pending",
            "unstable_grid","deferred_marks","value_conflict","grid_suspended","skill_transition",
            "picker_open","unverified_rare","disputed_rare","strongRepeat","second_purchase"))
        and not any(src==self.phase and rd==self.lastRound for src,rd,_ in self.book.entries)):
        from clue_preview import hint as preview_hint
        from decision.menu import offer_rows
        rows=offer_rows(self.audit["offers"])
        if (self.phase!="buy" or all(fee==self.rules.buy_price for _,fee,_ in rows)):
            preview_hint(view,rows,self.phase,self.clue_preview.current(self,rows),
                 owner_unknown=self.audit.get("lot_owner_unknown"))
    self.price_axis.project(view,preview=not (self.issue or self.grid_disputed or self.audit.get('grid_suspended')))
    return view
 def preview_bid(self,view,now):
    # Never reuse a price, action or cap while the final board is disputed.
    scope=(self.venue,self.lastRound,self.hero)
    if (not self.room or not self.venue or self.collection.conflict or self.endVotes
            or self.reset_vote or self.phase!='bid' or view.get('mode') in ('stop','done')):
        self.bid_preview=None
        return
    if view.get('q') and not self.issue and not self.grid_disputed and not self.audit.get('unstable_grid'):
        self.bid_preview=(scope,now,tuple(view['q']))
    elif (self.bid_preview and self.bid_preview[0]==scope and 0<=now-self.bid_preview[1]<=5
          and view.get('mode') in ('wait','read') and not view.get('q')
          and (self.audit.get('unstable_grid') or self.audit.get('board_pending'))
          and not view.get('catalogueSupport',{}).get('conflict')):
        view.update(readOnly=True,previewValue=dict(label='上次终拍估值',values=list(self.bid_preview[2])))
        for key in ('slot','cap','bid','risk','economics','rush','currentPrice','currentCover','rivalJump'):
            view.pop(key,None)

 def add_preview(self,view):
    # Presentation only. Never feed a relaxed estimate into decisions or calibration.
    if (not self.room or not self.venue or self.bank.room!=self.venue
        or self.phase not in ('buy','pub','lot','gift','bid') or view.get('mode') in ('done','stop')
        or self.reset_vote or self.endVotes or self.collection.conflict):return
    if view.get('q'):
        self.support.cancel()
        if not self.issue:
            self.previous_quote=(self.venue,view.get('round') or self.lastRound,tuple(view['q']))
        return
    if not (view.get('uiBoard') or self.issue or self.facts):return
    if self.audit.get("board_pending"):
        view.update(title="正在计算货值",reason="格盘已更新 · 暂不报价",refining=True,readOnly=True)
        if self.previous_quote and self.previous_quote[0]==self.venue:
            view["previewValue"]=dict(label="更新前估值",values=list(self.previous_quote[2]))
        return
    if self.audit.get("mean_pending"):
        view.update(title="正在核对均价",reason="新线索计算中 · 暂不报价",refining=True)
        view["readOnly"]=True
        if self.tiles and self.key:
            proof=self.support.get((self.venue,self.key),getattr(self.bank,"layout",None),background=True)
            if proof.get("floor") or proof.get("conflict"):
                view["catalogueSupport"]=proof
                if proof.get("preview"):
                    view["previewValue"]=proof["preview"]
                if proof.get("conflict"):
                    view.update(title="线索待复核",reason=proof["conflict"])
                elif proof.get("floor"):
                    view.update(reason="已知下限 "+coins(proof["floor"])+" · 暂不报价")
                return
    if (self.issue in (None,SPARSE) and self.tiles
        and self.key and self.key[2]==self.compiled_facts()
        and not self.grid_disputed and self.key==self.failed_evidence):
        # Price proofs always precede relaxed previews and old estimates.
        token=(self.venue,self.key)
        proof=self.support.get(token,getattr(self.bank,'layout',None))
        if proof.get('floor') or proof.get('conflict'):
            for field in ('bid','cap','risk','economics','rush','slot','cards','quickQuote','previewValue'):
                view.pop(field,None)
            if view.get('mode')=='go':view['mode']='read'
            view['catalogueSupport']=proof
            view['readOnly']=True
            if proof.get('conflict'):
                view.update(title='线索待复核',reason=proof['conflict'])
                return
            if view.get('refining'):
                view.update(title='正在补算货值',reason='已确认下限，正在核验更多摆法 · 暂不报价')
                return
            if proof.get('groups'):
                view['title']='线索下限 · 暂不报价'
                view['reason']='、'.join(g['label']+'至少'+str(g['minimum'])+'件' for g in proof['groups'])+' · 尚无可靠分布'
                return
        if not self.preview_cache or self.preview_cache[0]!=token:
            self.preview_cache=(token,None)
            closed,rows,facts,_,confirmed=self.key[:5]
            retained=tuple((k,v) for k,v in facts if k<8500)
            unmarked=tuple(tuple((k,v) for k,v in row if k not in ('topCell','topAxes')) for row in rows)
            attempts=[]
            if unmarked!=rows:attempts.append((unmarked,facts,'未限极值位置', sorted({key[2] for key in self.extrema})))
            for subset in dict.fromkeys((retained,())):
                if subset!=facts:
                    attempts.append((rows,subset,'未计均价' if subset else '仅按格盘',
                                     [k for k,v in facts if (k,v) not in subset]))
            for geometry,subset,label,omitted in attempts:
                try:
                    post=Evidence(closed,geometry,subset,(0,0.),confirmed,Evidence.reveal_from_key(self.key)).estimate(
                        self.bank,(),None,recover=False)
                    if supported(post):
                        self.preview_cache=(token,dict(label=label,values=list(post['q']),omitted=omitted))
                        break
                except Exception as error:
                    self.audit['preview_error']=type(error).__name__
        if self.preview_cache[1]:
            if proof.get('floor',0)>self.preview_cache[1]['values'][0]:
                return
            view['previewValue']=self.preview_cache[1]
            return
    if view.get('catalogueSupport'):return
    prev=self.previous_quote
    if prev and prev[0]==self.venue:
        view['previewValue']=dict(label=f'第{prev[1]}轮旧值',values=list(prev[2]))
    elif len(self.bank.total):
        view['previewValue']=dict(label=self.venue+'历史',values=[
            int(v) for v in np.percentile(self.bank.total,[10,25,50,90])])
 def explain(self,view):
    if self.phase!='pub':self.public_key=None
    if not self.room or self.phase not in ('buy','pub','lot','gift','bid') or view.get('mode')=='done':return view
    r=self.audit.get('round',self.lastRound)
    if self.facts:
        view['facts']=[txt(k)+' '+fact_value(k,v) for k,v in self.facts.items()]
        k=next(reversed(self.facts))
        applied=bool(view.get('q') and self.p and represented(k,self.p.get('seen',()),self))
        source=self.received.get(k)
        view['lastFact']=dict(id=k,label=txt(k),value=fact_value(k,self.facts[k]),applied=applied,
                              source=source[0] if source else None,round=source[1] if source else None)
        if source==(self.phase,r) and self.phase in ('lot','buy') and not view.get('secondPurchase'):
            prefix={'lot':'竞得','buy':'已购','pub':'公示'}[self.phase]
            state=' · 已纳入估值'
            if k in self.duplicates:
                state=' · 已知信息'
                applied=True
            if k in view.get('catalogueChecked',()):state=' · 已核对品类小计'
            if k in view.get('approxCategory',()):state=' · 小计近似估值'
            view.update(title=prefix+' · '+txt(k),phase=self.phase,round=r,
                        reason=fact_value(k,self.facts[k])+(state if applied else ' · 已记录，'+(self.issue or '等待格盘')))
            if k==8002 and view.get('unitNote'):view['reason']=view['unitNote']
            if view.get('mode') in ('go','pass'):
                # Only a received result, never a pending rival bid.
                view.pop('slot',None);view.pop('cards',None)
            view['mode']='read'
            return view
    if self.phase=='pub':
        cards=self.audit.get('offers',[])
        k=cards[0]['id'] if cards and cards[0]['given'] and cards[0].get('source','pub')=='pub' else None
        if k:self.public_key=(r,k)
        if self.public_key and self.public_key[0]==r:
            k=self.public_key[1]
            view['title']='公示 · '+txt(k)
            reveal=view.get('reveal')
            if k in self.facts:
                view['reason']=fact_value(k,self.facts[k])+(' · 已纳入估值' if view.get('q') and self.p and represented(k,self.p.get('seen',()),self) else ' · 已记录')
                if k in self.duplicates:view['reason']=fact_value(k,self.facts[k])+' · 已知信息'
                if k==8002 and view.get('unitNote'):view['reason']=view['unitNote']
                if view.get('q') and self.p and k in self.p.get('meanProof',{}):
                    n,total=self.p['meanProof'][k]
                    view['reason']=f"图鉴核对 · 样本均为 {n} 件，合计 {total:,} 币"
            elif self.issue:view['reason']=self.issue
            elif CARDS[k]['f']==8:view['reason']='已读到线索类型，数值待确认'
            elif not ART and 'p' in reveal_fields(k):
                entry=self.book.entries.get(('pub',r,k),{})
                view['reason']=outline_detail(entry)
            elif picture_count(k) and self.book.entries.get(('pub',r,k),{}).get('pictureMarks'):
                marks=self.book.entries['pub',r,k]['pictureMarks']
                view['reason']=picture_detail(marks,picture_count(k),view.get('identified'))
            elif reveal and reveal['id']==k:
                n=len(reveal['items']);target=reveal['expected']
                categories=Counter(t['c'] for t in reveal['items'] if t.get('c'))
                desc='、'.join(c+(' ×'+str(count) if count>1 else '') for c,count in categories.items())
                if CARDS[k]['f']==3:
                    view['reason']=f'格盘已读 {n} 件 · 含此前已知轮廓' if n else '尚未确认该品质轮廓'
                elif target and n<target:
                    view['reason']=f'已确认新增 {n}/{target} 件 · 其余 {target-n} 件未确认'
                else:
                    view['reason']=f'新增识别 {n} 件 · '+(desc or (f'本次揭示 {target} 件' if target else '已读轮廓')) if n else '核对中 · 已知标记可能重复'
            else:view['reason']='正在核对格盘上的新增信息'
        elif self.issue:view.update(title='公共线索 · 核对格盘',reason=self.issue)
        elif self.audit.get('visible_pictures',{}).get('unread') and not self.issue:
            view.update(title='公共线索 · 已翻牌',reason='卡名未读清 · 正在核对格盘图案')
            if view.get('identified'):
                view['reason']=f"卡名未读清 · 格盘已识别 {len(view['identified'])} 件物品"
        elif view.get('title')=='查看公共线索':view.update(title='公共线索 · 等待翻牌',reason='等待本轮公示翻牌')
    return view
 def display(self,raw):
    # Never carry a buy/bid action into a reveal. This view is non-actionable
    # and restricted to one known round. Invalidated facts force a fresh solve.
    if self.phase!='pub' or raw['mode']=='done':
        self.pub=None
        if self.phase in ('buy','lot') and raw.get('q'):
            self.view=self.static_view(raw)
            self.view.pop("reveal",None)
            self.view_key=self.key
        if self.phase in ('buy','lot') and raw['mode']=='wait' and self.room:
            r=self.audit.get('round',self.lastRound)
            prior=self.view if self.view and self.view_key==self.key and self.view.get('round')==r and self.view.get('facts')==[txt(k)+' '+str(v) for k,v in self.facts.items()] else {}
            self.audit['read_status']=raw['reason']
            if self.issue and not self.audit.get('unstable_grid') and '符合当前' in self.issue:prior={}
            title='等候技能揭示' if self.audit.get('skill_transition') else '重读格盘' if self.issue else ('确认本局投入' if raw['title']=='核对本局投入' else '等待线索卡片')
            if self.issue and not self.audit.get('unstable_grid') and not self.audit.get('skill_transition'):title='核对估值条件'
            if self.audit.get('disputed_rare'):title='复核稀有标记'
            reason=self.issue or raw['reason']
            if reason=='正在等候线索卡片':reason='等待卡片出现，暂不购买'
            return out('wait',title,reason,**dict(prior,phase=self.phase,round=r))
        return raw
    if not self.room or not self.lastRound:return raw
    r=self.audit.get('round',self.lastRound)
    if r!=self.lastRound:return raw
    facts=tuple(sorted(self.facts.items()))
    if self.pub is None or self.pub[0:2]!=(r,facts):
        initial=self.view if self.view and self.view_key==self.key and self.view.get('round')==r and self.view.get('facts')==[txt(k)+' '+str(v) for k,v in self.facts.items()] else {}
        if not initial and self.hero==2 and self.skill.confirmed and self.skill.closed=='CBA'[:r] and not self.issue:
            # A private purchase may finish confirming on the first public frame.
            # Recondition the confirmed board on the new facts before displaying it.
            self.current=self.skill.confirmed
            updated=self.update(None)
            if updated.get('q'):initial=self.static_view(dict(updated,round=r))
        self.pub=(r,facts,initial,'正在读取本轮公共线索')
    _,_,info,reason=self.pub
    if raw.get('q') and raw['mode']=='read':
        view=self.static_view(raw)
        if not view.get('reference') and info.get('reference'):view['reference']=info['reference']
        info=view
        # The public reveal belongs only to this screen. Keep its updated
        # distribution for menu transitions without reporting a second award.
        self.view={k:v for k,v in view.items() if k!="reveal"}
        self.view_key=self.key
        if not raw['reason'].startswith('未识别'):reason=raw['reason']
    elif self.issue and self.audit.get('round') and not self.p:
        info={};reason=self.issue
    if raw['mode']!='read':self.audit['read_status']=raw['reason']
    self.pub=(r,facts,info,reason)
    return out('read','查看公共线索',reason,**dict(info,phase='pub',round=r))
 @staticmethod
 def static_view(x):
    return {k:v for k,v in x.items() if k in {
        'hero','round','q','hist','repeatBox','progress','ess','facts','closed','visible','skill','space','cellPrice','unitNote',
        'identified','joint','coarse','priorInfo','layoutApproximation','sceneTail','uiBoard','scanGap','catalogueChecked','approxCategory','layouts','aCells','aLarge','spent','reference','tail','highestGrade','gradeFact','rare','reveal','regions','anchors','packing'}}
 def finish_receipt(self,receipt):
    self.done=True
    gross=self.receipt_tracker.label() if not receipt else None
    reason=('已核对获拍者结算数字' if receipt else
            '仅采集货值，盈亏未核实' if gross else '结算不完整，未采信')
    return out('done','结算结束',reason,receipt=receipt,valueOnly=gross,settlementEnded=True)
 def remember_purchase(self,r,offers,fee,now):
    # A last-frame spend plus one disappearing button is a candidate,
    # never by itself a receipt. Require the expected independent pictures.
    labels=tuple(c.get('id') for c in offers)
    previous=self.last_menu
    if previous and previous[:2]==(r,labels) and fee is not None and fee-previous[2]==self.rules.buy_price:
        lost=[j for j,c in enumerate(offers) if not c.get('price')]
        if ART and len(lost)==1 and labels[lost[0]] in range(2001,2007):
            self.late_grid=None
            self.late_picture=(r,labels[lost[0]],lost[0],fee,previous[3],now)
    if (fee is not None and len(labels)==3 and all(labels) and
        all(c.get('price')==self.rules.buy_price and not c.get('given') for c in offers)):
        self.last_menu=(r,labels,fee,tuple(self.current))

 def finish_picture(self,now):
    if not self.late_picture:return
    r,k,slot,fee,base,at=self.late_picture
    token=('buy',r,k)
    if (now-at>12 or r!=self.lastRound or token in self.book.entries
            or self.phase not in ('buy','bid','idle','pub')):
        self.late_picture=None
        return
    if self.audit.get('spent')!=fee or self.grid_disputed or self.issue:return
    _,details=self.identity.apply(self.current)
    added=[t for t in details if not any(tile_mask(t)&tile_mask(b) for b in base)]
    if len(added)!=CARDS[k]['args'][1]:return
    marks=[{f:t[f] for f in ('x','y','q','w','h')} for t in added]
    self.book.entries[token]=dict(id=k,source='buy',round=r,slot=slot,
        pictureMarks=marks,count=len(marks))
    self.audit['late_purchase']=k
    self.late_picture=None

 def continue_box(self, *, suspended=False):
    post=self.p
    if suspended:
        saved=self.suspended_grid
        if (self.phase!='idle' or not saved or not matching_stream(self)
            or saved[:2]!=(self.stream.match,self.continuation_scope)
            or not self.current or self.current!=self.tiles
            or self.audit.get('disputed_rare') or self.audit.get('picker_open')
            or self.audit.get('verified_subset') or self.audit.get('unverified_rare')
            or (self.hero==2 and self.skill.closed!=self.key[0])):
            return
        post=saved[2]
    if (not self.stream or not self.room or not self.started or not self.key or not post
        or self.final_seen or self.collection.conflict or self.issue or self.grid_disputed
        or self.endVotes or self.reset_vote or self.done or not self.transition_until
        or time.monotonic()>self.transition_until or self.key[2]!=self.compiled_facts()
        or self.audit.get('unstable_grid') or self.audit.get('skill_transition')
        or self.audit.get('value_conflict') or self.audit.get('deferred_marks')
        or self.continuation_scope!=(self.venue,self.hero,self.lastRound,self.key)
        or self.audit.get('round',self.lastRound)!=self.lastRound):
        return
    req=self.stream.request
    if not req or req[0]!=(self.stream.match,self.venue,self.key) or not req[1]:return
    self.audit.update(transition=True,round=self.lastRound)
    evidence=req[3][1]
    self.audit.update(evidence.reveal.fields())
    # Retire the menu immediately. Keep the exact previously verified
    # evidence object, including all skill and selection constraints.
    self.stream.request_work(self,evidence,req[1],None)
    latest=self.stream.latest
    box=latest[1] if latest and latest[0]==self.stream.epoch.value else None
    # A filtered preview is valid for these exact observations even before
    # the first new batch. Never promote it to a bid or a suspended solve.
    reused=box and box.get('progress',{}).get('reused')
    if suspended and reused:box=None
    if not suspended:self.box=None if reused else box
    info=valuation_view(post,self.tiles,hero=self.hero,phase=self.phase,facts=self.facts,
        box=box,spent=self.spent,reference=self.ref,closed=self.key[0],identified=[],
        unverified_rare=False,reveals={})
    if box:
        info.update(q=box['q'],progress=box['progress'])
        for field in ('ess','layouts'):
            if field in box:info[field]=box[field]
    scene_live.record(self,evidence,info)
    self.price_axis.remember(info,box or post,(self.view,self.pub[2] if self.pub else None),
                             preview=self.price_preview)
    return info

 def transition_view(self,info):
    pending=self.late_picture is not None or self.generic.pending is not None
    exact=(info.get('cellPrice') or {}).get('exact')
    title='切换中 · 货值已确定' if exact else '切换中 · 持续估值'
    if self.audit.get('stream_error'):title='切换中 · 采样待恢复'
    return out('read',title,'按已确认格盘计算 · 新线索待核' if pending else '等待下一画面 · 暂不操作',
               readOnly=True,transition=True,phase=self.phase,round=self.lastRound,
               **self.static_view(info))

 def bridge(self,im,now):
    # Transition frames are not permission to act. Use the last validated
    # posterior only while its evidence is still current, never an old menu.
    if (not self.stream or not self.room or self.collection.conflict or self.grid_disputed
        or self.endVotes or self.reset_vote or self.final_seen or not self.key or not self.started
        or self.lastRound not in (1,2,3,4) or not self.transition_until or now>self.transition_until):
        return
    if self.key[2]!=self.compiled_facts():return
    self.audit['transition']=True
    if not self.current and self.tiles:
        # A failed contour scan just before a rush wipes current, not the
        # verified grid. Retire offers and keep sampling without showing advice.
        self.audit['grid_suspended']=True
        req=matching_stream(self)
        if req and self.suspended_grid:
            self.stream.request_work(self,req[3][1],req[1],None)
        return wait('等待格盘恢复 · 暂不报价')
    if self.suspended_grid and self.p is None:
        # A rejected scan can leave the confirmed board intact. Idle frames
        # cannot validate it or start a new solve with a different scene.
        # Preserve the pool until an active frame checks the full key again.
        self.audit['grid_suspended']=True
        info=self.continue_box(suspended=True)
        if not info:return wait('等待格盘恢复 · 暂不报价')
        self.audit['suspended_preview']=True
        return dict(self.transition_view(info),reason='上次确认的格盘 · 等待复核，暂不操作')
    if self.late_picture and self.hero!=2 and now-self.late_picture[-1]<=7:
        # The grid can remain visible behind the countdown. Only revisit
        # existing candidate outlines under repeated matching live pixels.
        probe=self.late_grid
        if probe and not picker_open(im[105:405,118:478]):
            try:
                current=self.read_board(im)
                if all(any(all(t.get(k)==b.get(k) for k in ('x','y','w','h','q'))
                           for t in current) for b in probe):
                    self.current=self.generic.observe(probe)
                    self.identity.scan(im,now,self.current,received=False)
                    self.audit['transition_grid']=True
            except ValueError:
                pass
    if self.pictures.receipt and self.current:
        self.pictures.observe(self.identity,im[105:405,118:478],now,self.current,None,[],self.audit)
    self.audit['round']=self.lastRound
    info=None
    if not (self.audit.get('transition_grid') or self.pictures.receipt or self.late_picture):
        info=self.continue_box()
    if not info:info=self.update(None)
    if not info.get('q'):return wait('复核新线索 · 暂不报价')
    return self.transition_view(info)

 def read_gift(self,im,answer,extras=()):
    r=self.lastRound
    self.phase='gift'
    self.lastkey=None;self.last_ref=None
    self.audit.update(round=r,gift_candidate=answer[0])
    source=('gift',r)
    limit=3 if self.hero==11 else 1
    now=time.monotonic()
    probe=self.audit.setdefault('giftProbe',{})
    if limit>1:probe['expected']=limit
    candidates={}
    conflicts=set()
    groups={}
    # Keep the revealed category names tied to the actual gift slot. The
    # same card id with different names is not a second confirmation.
    for row in (probe,*probe.get('slots',())):
        names=row.get('namedCategories')
        if not names:continue
        key=5000+len(names)
        if groups.setdefault(key,names)!=names:conflicts.add(key)
    for k,v in (answer,*extras):
        if k not in CARDS or (CARDS[k]['f']==8 and v is None):continue
        if candidates.setdefault(k,v)!=v:conflicts.add(k)
    for k,v in candidates.items():
        names=groups.get(k)
        vote=(r,k,names or v)
        if k in self.gift_locked and v is not None and k not in conflicts and self.gift_locked[k][0]==r:
            self.record(k,v,source)
        if k in conflicts or (k in self.gift_locked and self.gift_locked[k]!=vote):
            conflicts.add(k)
            self.gift_vote.pop(k,None)
            continue
        if k in self.gift_locked:continue
        if len(self.gift_locked)>=limit:
            conflicts.add(k)
            continue
        prev=self.gift_vote.get(k)
        self.gift_vote[k]=(vote,now)
        repeat=prev and prev[0]==vote and now-prev[1]<=2.5
        if v is not None:
            if not repeat:self.numeric.pending.pop((*source,k),None)
            self.record(k,v,source)
        if not repeat:continue
        if v is not None and self.facts.get(k)!=v:
            conflicts.add(k)
            continue
        self.gift_locked[k]=vote
        entry=self.book.entries.setdefault((*source,k),dict(id=k,source='gift',round=r,slot=0))
        if names:
            entry['namedCategories']=names
            self.history.skills.update(names)
            self.disclosures.listed.update(names)
    if conflicts:
        probe['conflicts']=sorted(conflicts)
        if limit==1:return wait('抢拍赠礼读数冲突，保留已确认线索')
    if not self.gift_locked:return wait('正在复核抢拍获赠线索')
    self.transition_until=now+30
    offers=[]
    for _,k,v in self.gift_locked.values():
        card=dict(id=k,given=True,price=None,source='gift',sourceRound=r)
        if k in (5001,5002) and v:
            card['namedCategories']=v
            v=None
        if v is not None:card.update(amount=v,amountStatus='read')
        offers.append(card)
    self.audit['offers']=offers
    probe['status']='confirmed' if len(offers)==limit else 'partial'
    if limit>1:probe['confirmedCards']=list(self.gift_locked)
    self.prepare(im,r)
    info=self.update(im)
    info.update(round=r,phase='gift')
    prefix=f'抢拍获赠 {len(offers)}/{limit}' if limit>1 else '抢拍获赠'
    label=prefix+' · '+txt(k)
    if v is not None:label+=' '+fact_value(k,v)
    return out('read',label,self.issue or '正在核对格盘和估值',**info)

 def free_view(self,r,rows,fee):
    from game_rules import VENUES
    from decision.menu import free_scenarios
    from valuation.service import Evidence
    hint=information_hint(rows,0,self.facts,self.skill.closed,
                          {k for _,_,k in self.book.entries},self.current)
    if not hint:return wait('正在核对免费卡名')
    view=dict(hint,mode='read',phase='buy',round=r,informationOnly=True,
              receipts=self.book.labels(txt,fact_value))
    if self.grid_disputed or self.issue or self.audit.get("value_conflict"):
        return wait('复核免费线索和格盘')
    if fee is None:
        return view
    rooms=(self.venue,) if self.venue else tuple(VENUES)
    evidence=Evidence.capture("",self.current,self.facts,(0,0.))
    key=(evidence,tuple(rows),r,self.reach,fee,rooms)
    if not self.free_job or self.free_job[0]!=key:
        if self.free_job:self.free_job[1].cancel()
        self.free_job=(key,_free_worker.submit(free_scenarios,*key))
    job=self.free_job[1]
    if not job.done():
        return out('read','免费选购 · 正在试算','按场次分别计算线索收益',phase='buy',round=r)
    if job.exception() is not None:
        self.audit['freeError']=type(job.exception()).__name__
        return view
    results=job.result()
    if not results:return view
    lines=[]
    for room in rooms:
        result=results.get(room)
        slot=result and result['slot']
        pick=f"第{slot}张" if slot else "未定" if result else "待核"
        lines.append(room[:2]+" "+pick)
    view.pop('slot',None)
    view.update(title='免费选购 · 分场初算',reason='  '.join(lines),freeScenarios=results)
    return view

 def history_view(self,im):
    self.lastkey=None
    self.final_snapshot=self.final_grid=self.bid_proof=None
    self.grid_sample=None
    self.board_state.pulse.ref=None
    if self.collection.conflict or not self.room or not self.started or not self.lastRound:
        return out('read','已有线索','等待本局场次确认')
    if history_panel.mode(im)!='record':
        self.history.close()
        return out('read','已有线索','切到「记录」可复核已获线索')
    lines=history_panel.bands(im)
    total=len(history_panel.row_starts(lines))
    if self.stream is not None:
        entries=self.history.poll(im,self.audit)
        if entries is None:
            panel=self.audit["historyPanel"]
            panel["total"]=total
            if self.history.summary:
                panel.update({k:self.history.summary[k] for k in ("verified","missing")})
            return out('read','已有线索',self.history.progress(total),gridRetained=True,
                receipts=self.book.labels(txt,fact_value)+self.history.labels(self.book,txt,fact_value))
    else:
        entries=self.history.read(im,self.ocr)
    status=self.history.observe(self,entries)
    status.update(bands=len(lines),total=total,missing=max(0,total-status["readRows"]))
    self.history.summary=status
    if self.role=='auto' and status.get('skillRole'):
        previous=self.hero
        self.hero=self.role_evidence.resolve(previous,status['skillRole'],self.audit,history=True)
        if self.hero!=previous:status['roleChanged']=True
    if status['recovered'] or status.get('skillCount') or status.get('roleChanged'):
        if not self.audit.get('correctedAmounts'):self.invalidate_advice()
    self.disclosures.listed.update(self.history.skills)
    labels=self.book.labels(txt,fact_value)+self.history.labels(self.book,txt,fact_value)
    message=self.history.progress(total)
    return out('read','已有线索',message,receipts=labels,gridRetained=True,
        facts=[txt(k)+' '+fact_value(k,v) for k,v in self.facts.items()])

 def _read(self,im):
    self.grid_input=None
    self.audit={};self.issue=None
    if self.done:return out('done','本局已结束','已停止取景。如需再试，请重新开始。')
    if im.shape[:2]!=(480,852):return wait('画面尺寸不符')
    phase=self.stage(im)
    if self.started and self.endVotes<2 and (phase=='bid' or (self.sold and phase in ('idle','history'))):
        banner=2 if self.sold else screen.sale_banner(im)
        if banner:
            self.sold=banner==2
            self.audit['sale_banner']=banner
            self.phase='idle'
            return wait('拍品成交，等待结算' if self.sold else '复核成交画面')
    if phase not in ('buy','bid'):self.venue_vote=None
    if phase!='bid':
        self.final_grid=None
    self.phase=phase
    if phase=='history':
        return self.history_view(im)
    self.history.close()
    if phase=='settle' and self.started:
        if not self.endVotes:
            self.endStart=time.monotonic();self.last_verified=None;self.animated=False
            self.countup_value=None;self.countup_change=self.endStart
            self.receipt_tracker=FinalValue()
        self.leave_at=None
        self.endVotes+=1
        try:
            inv=self.inventory.observe(im,self.stable_tiles,ITEMS,self.ocr)
            if inv:self.audit['inventory']=inv
        except Exception as err:self.audit['inventory_error']=type(err).__name__
        try:result=self.settlement(im)
        except Exception as e:
            self.audit['receipt_error']=type(e).__name__;result=None
        # The receipt counts up for several seconds. Temporary equal values
        # (even arithmetic matches) below the visible catalogue floor are invalid.
        if result and self.last_full and result['value']<self.last_full:result=None
        now=time.monotonic()
        self.collection.sample(im,now)
        ms=round(1000*(now-self.endStart))
        # A slow reveal can hold an arithmetically correct subtotal for seconds.
        # Never use the empty three-seat payout row to infer any monetary value.
        digits=self.audit.get('receipt_numbers') or ()
        if len(digits)==3 and (digits[1] or 0)>0 and payouts_pending(im):
            self.audit['payouts_pending']=True
            self.receipt_tracker.feed(ms,self.audit,self.last_full,0)
            self.receipt=None;self.animated=True;self.countup_change=now
            if ms>=80000:return self.finish_receipt(None)
            return wait('正在确认结算')
        self.receipt_tracker.feed(ms,self.audit,self.last_full,0)
        values=self.audit.get('receipt_numbers')
        amount=values[0] if values else None
        if amount is not None and amount!=self.countup_value:
            if self.countup_value is not None:self.animated=True
            self.countup_value=amount;self.countup_change=now
        # A changing portrait banner does not invalidate three identical
        # monetary fields. Withhold attribution if the winner is uncertain.
        stable_amounts=bool(result and self.receipt and all(
            result.get(k)==self.receipt.get(k) for k in ('value','cost','winnerNet')))
        # Keep raw title votes separate from the merged receipt. Otherwise
        # one ambiguous frame overwrites every subsequent clear reading.
        if not stable_amounts:self.winner_votes={True:0,False:0}
        if result:
            won=result.get('won')
            if won is not None:self.winner_votes[won]+=1
            winner=next((k for k,n in self.winner_votes.items()
                         if n>=2 and not self.winner_votes[not k]),None)
            result=dict(result,won=winner)
        if self.endVotes>1 and not stable_amounts:self.animated=True
        if not stable_amounts:self.last_verified=now
        verified=(stable_amounts and
                  now-self.last_verified>=(.65 if self.animated else .40))
        self.receipt=result
        # Reveal animations may last much longer than seven seconds. Only
        # expire an inactive screen, never an advancing counter.
        inactive=now-self.endStart>=7.0 and now-self.countup_change>=2.
        if self.endVotes>=2 and (verified or inactive):
            return self.finish_receipt(result if verified else None)
        return wait('正在确认结算')
    if self.endVotes>=2:
        # A hover/fade or a single missed frame must not end the match.
        now=time.monotonic()
        if self.leave_at is None:self.leave_at=now;self.receipt=None
        if now-self.leave_at<.35:return wait('复核结算画面')
        return self.finish_receipt(None)
    self.endVotes=0;self.receipt=None
    # The private gift has no normal round header. Read only in an
    # established match before final bidding and never reuse an action.
    if phase not in ("idle","buy","pub","lot"):self.gift_vote.clear()
    if phase in ('buy','pub','lot'):self.transition_until=time.monotonic()+30
    elif phase in ('settle','bid'):self.transition_until=None
    if (phase in ("idle","buy","pub","lot") and self.started and self.room
        and self.lastRound in (2,3,4) and not self.final_seen and not self.collection.conflict
        and (phase=="idle" or cards.gift_cyan(im)>=180 or
             (self.hero==11 and any(cards.gift_cyan(im[y:])>=180 for y in cards.GIFT_OFFSETS)))):
        probe={"phase":phase}
        self.audit["giftProbe"]=probe
        answer=cards.rush_gift(im,self.ocr,probe)
        extras=()
        if self.hero==11:
            if len(self.gift_locked)<3:
                extras=cards.stacked_gifts(im,self.ocr,probe)
            if answer or extras or probe.get('status')=='unread_answer':
                probe['expected']=3
                if (not probe.get('slots') and len(self.gift_locked)<3
                        and time.monotonic()>=self.next_extra_gift):
                    extras=cards.extra_gifts(im,self.ocr)
                    self.next_extra_gift=time.monotonic()+.25
                if extras:probe['extraCandidates']=[k for k,_ in extras]
                if not answer and extras:
                    answer,*extras=extras
        if answer:
            probe.update(status="candidate",card=answer[0])
            return self.read_gift(im,answer,extras)
    if phase!="idle":self.gift_vote.clear()
    if phase=='idle':
        bridge=self.bridge(im,time.monotonic())
        if bridge:return bridge
    if phase=='idle' or phase=='settle':
        self.lastkey=None;self.memo.clear();self.last_ref=None;self.skill.prev=None;return wait('等待选购、线索或终拍界面')
    if self.collection.conflict and phase=='bid':
        return out('stop','场次冲突','仅保留日志')
    if phase=='bid':
        self.reset_vote=None;self.lastkey=None
        return self.bid(im)
    # Do not send empty or transitional card views through a full batch.
    round_word=self.ocr(im,[(320,14,385,40)])[0]
    m=re.search('[第弟]([1-4])回',norm(round_word[0]))
    if not m:self.venue_vote=None;self.lastkey=None;return wait('尚未读稳轮次')
    r=int(m[1])
    self.audit['round']=r
    if self.lastRound>r or self.final_seen:
        vote=(phase,r)
        if self.reset_vote!=vote or round_word[1]<.7:
            self.reset_vote=vote if round_word[1]>=.7 else None
            self.lastkey=None;return wait('复核轮次，保留已知线索')
        self.done=True;return out('done','轮次已重置','为避免跨局沿用，已停止共享。')
    self.reset_vote=None
    if self.collection.conflict:return out('stop','场次冲突','仅保留日志')
    # A portrait does not prove that the round-four reveal actually fired.
    verify_skill=self.hero==8 and r==4 and phase=='buy' and not self.role_evidence.all_grades
    public_ids={k for src,rd,k in self.book.entries if src=="pub" and rd==r} if phase=="lot" else ()
    menu=cards.observe(im,phase,None if verify_skill else self.hero,self.ocr,mark,self.facts,self.audit,
                       public_ids=public_ids)
    if self.audit.get("public_fade"):
        self.lastkey=None
        return wait("公示结束，等待竞拍卡片")
    if menu is None:
        self.venue_vote=None
        # The result text sometimes fades before the board stops flashing.
        # Continue scanning only the current, confirmed reveal. Never reuse
        # the action, button prices or purchase state from the old menu.
        if (self.room and self.clue and self.epoch==(phase,r)
            and (phase,r,self.clue) in self.book.entries):
            self.audit['recheck_board']=self.clue
            self.prepare(im,r)
            if not self.issue:
                info=self.update(im);info['round']=r
                if not self.issue:
                    self.lastkey=None
                    return out('read','复核已获线索',txt(self.clue)+' · 已按当前格盘复算',**info)
        # The grid remains observable while a missing card is retried.
        # Never carry over a buy/bid action or treat a blank card as a receipt.
        if (self.room and self.lastRound==r and not self.clue
            and self.confirm(('grid-only',phase,r))):
            self.audit['grid_only']=True
            self.prepare(im,r)
            if not self.issue:
                info=self.update(im)
                if not self.issue:
                    return out('read','复核格盘','线索卡未读清 · 已按格盘复算',**dict(info,round=r))
        self.book.observe(phase,r,[])
        return wait('正在等候线索卡片')
    offers,bought,title=menu.offers,menu.bought,menu.title
    if phase=='buy' and re.search('已购[12]',bought[0]):
        self.audit['purchase_seen']=True
    current_fee=self.expense(im,menu.paid_word)
    if phase=='buy' and self.room:self.remember_purchase(r,offers,current_fee,time.monotonic())
    if phase=='lot':
        self.lot.observe(r,offers,current_fee,self.spent,self.book,self.audit)
    rows=menu.rows
    self.offer_values(r,offers)
    self.audit.update(offers=offers,spent=current_fee,confidence=menu.confidence)
    portraits=faces(im)
    face,confidence,_=portraits[0]
    live=tuple(idx if score>=.85 and idx else None for idx,score,_ in portraits[1:])
    if live==self.faces_prev and len(live)==3:
        self.rivals=[new or prev for new,prev in zip(live,self.rivals)]
    self.faces_prev=live
    self.audit['opponent_skills']=self.rivals
    self.observe_rush(im,r)
    self.audit.update(skill=title,portrait=face,portrait_score=confidence)
    observed_role=self.role_evidence.local_portrait(im,portraits[0],self.audit)
    if observed_role==8:self.audit['portrait']=8
    if title==8 and r==4 and phase=='buy':self.role_evidence.all_grades=True
    self.prepare(im,r,title or observed_role)
    if self.hero==8 and r==4 and phase=='buy':
        self.role_evidence.grade_frame(im,self.audit.get("candidate_grid"),self.audit)
    if self.late_picture and phase=='buy':
        before=self.late_picture[4]
        added=[t for t in self.audit.get('candidate_grid',[]) if t.get('q') and t.get('w')
               and not t.get('region') and not any(tile_mask(t)&tile_mask(b) for b in before)]
        self.late_grid=added if len(added)==CARDS[self.late_picture[1]]['args'][1] else None
    if self.audit.get('freeSlots'):self.free_seen=True
    if (self.free_seen and not self.collection.conflict
        and (not self.room or (self.free_choice and r in (2,3)))):
        pending=self.free_room(im,r)
        if pending:return pending
    if phase=='buy':
        shown=[c for k,c,g in rows if c and not g]
        stable=self.confirm(('buy',r,tuple(rows)))
        if self.audit.get('freeSlots') and not self.room:
            self.venue_vote=None
            if not stable:return wait('正在复读免费选购状态')
            # The free menu has no venue marker. Never train or price bids
            # against an assumed room. Keep the original slots after a reveal.
            self.lastRound=r
            return self.free_view(r,rows,current_fee)
        if len(shown)>=2 and len(set(shown))==1:
            pending=self.check_venue('buy',shown[0])
            if pending:return pending
        else:
            self.venue_vote=None
            if not self.room:return wait('等待至少两张同价私报，确认场次')
        if not stable:return wait('正在复读选购状态')
    elif not self.room:
        self.lastRound=r
        if self.free_seen:
            return out('read','免费选购 · 待确认场次','请在右侧选择本局场次，继续估值',phase=phase,round=r)
        label='公共线索' if phase=='pub' else '线索拍卖'
        return out('wait','第 '+str(r)+' 轮 · '+label,'中途接入，等选购价或终拍档位确认场次',phase=phase,round=r)
    elif not self.confirm((phase,r,tuple((k,g) for k,_,g in rows) if phase=='lot' else tuple(rows))):return wait('正在复核线索')
    self.started=True;self.lastRound=r
    if current_fee is not None:self.spent=current_fee
    if self.opening_at is None:self.opening_at=time.monotonic()
    # The portrait can be hidden by the initial activation animation.
    if (not self.hero and self.role=='auto' and r==1 and phase=='buy'
        and len(self.current)>6 and time.monotonic()-self.opening_at<1.3):
        return wait('等待首轮角色技能显示')
    extra_free=bool(self.audit.get('freeSlots') and any(g for _,_,g in rows)
                    and all(not g or ('buy',r,k) in self.book.entries for k,_,g in rows))
    second=extra_free or second_purchase(self,r,rows,current_fee)
    if second:self.audit['second_purchase']=True
    self.observe_menu_targets(phase)
    info=self.update(im);info['round']=r
    if self.issue and not (phase=='buy' and self.issue==SPARSE):return out('wait','暂停建议',self.issue,**info)
    if phase=='buy' and self.rush_vote and not self.rush_round:
        return out('wait','核对抢拍状态','正在确认是否本轮终拍',**info)
    if phase=='pub':
        k=offers[0]['id'] if offers[0].get('source')=='pub' else None
        return out('read','查看公共线索',txt(k) if k else '等待本轮公示翻牌',**info)
    collected=next((k for (src,rd,k) in reversed(self.book.entries) if (src,rd)==(phase,r)),None)
    if extra_free and self.p and info.get('q') and not self.issue:
        if all(not g or CARDS[k]['f']!=8 or k in self.facts for k,_,g in rows):
            info['secondPurchase']=True
        else:return out('read','正在复核已购免费线索','等待读数',**info)
    elif second and self.p and info.get('q') and not self.issue and (
            collected not in self.facts or represented(collected,self.p.get('seen',()),self)):
        info['secondPurchase']=True
    elif collected or any(g for _,_,g in rows) or (phase=='buy' and re.search('已购[12]',bought[0])):
        obtained=next((c['id'] for c in offers if c.get('source')==phase),collected)
        if not obtained and any(c.get('source') for c in offers):
            return out('read','等候本轮线索','上一阶段卡片正在退场',**info)
        if obtained:
            label=('竞拍结果' if phase=='lot' else '已购')+' · '+txt(obtained)
            detail='数值尚未读稳，暂未计入' if CARDS[obtained]['f']==8 else '请核对格盘新增标记'
            reveal=info.get('reveal')
            if reveal and reveal['id']==obtained and CARDS[obtained]['f']==3:
                detail=f"格盘已读 {len(reveal['items'])} 件 · 含此前已知轮廓"
            if reveal and reveal['id']==obtained and reveal['expected']:
                n=len(reveal['items']);target=reveal['expected']
                detail=f'确认新增 {n}/{target} 件 · '+('已计入格盘' if n>=target else f'其余 {target-n} 件未确认')
            entry=self.book.entries.get((phase,r,obtained),{})
            pictures=entry.get('pictureMarks')
            if not ART and 'p' in reveal_fields(obtained):
                detail=outline_detail(entry)
            elif pictures:
                detail=picture_detail(pictures,picture_count(obtained),info.get('identified'))
            if obtained in self.facts:detail=fact_value(obtained,self.facts[obtained])+' · 已记录'
            return out('read',label,detail,**info)
        return out('read','本轮已选，不再购买','等待下一阶段。',**info)
    if phase=='buy'and any(c and c!=self.rules.buy_price for _,c,_ in rows):return wait('价格不统一，等待确认')
    if phase=='lot' and any(cost and cost>MAX_CARD_READING for _,cost,_ in rows):return wait('线索竞价异常')
    if current_fee is None:return out('wait','核对本局投入','投入未读清，暂不花币',**info)
    if self.issue==SPARSE:
        return out('read','正在补算货值',self.issue,_privateRows=rows,**info)
    if self.stream:
        if not self.menu_clock or self.menu_clock[:2]!=(phase,r):
            self.menu_clock=(phase,r,Countdown(),time.monotonic())
        clock=self.menu_clock[2]
        now=time.monotonic()
        clock.observe(im,self.ocr,now,menu=True)
        self.audit['menu_clock_source']=clock.source
        if clock.result is not None and clock.verified is not None and now-clock.verified<.5:
            info['menuSeconds']=clock.result
        info['menuElapsed']=int(now-self.menu_clock[3])
    return self.choose(phase,r,rows,info)
 def observe_menu_targets(self,phase):
    if (self.offer_mode=="menu" and self.room and not self.issue
        and not self.grid_disputed and not self.collection.conflict):
        from valuation.offer_presence import observe
        self.menu_z_seen |= (2,5) in observe(frozenset(),self.audit,phase,self.venue)

 def skip_highest_card(self):
    from game_rules import grade_signals
    return (self.menu_z_seen and self.rules==WEALTHY and not self.collection.conflict
            and 8001 not in self.facts and 0 not in grade_signals(self.facts,4)
            and not self.audit.get("value_conflict"))
 def choose(self,phase,r,rows,info):
    actionable=info.get('secondPurchase') or not any(given for _,_,given in rows)
    if (self.p and (self.p.get("cellPrice") or {}).get("exact")
        and actionable and not self.audit.get("lot_lock")
        and not self.audit.get("lot_pending")):
        return out("pass","整箱价值已确定","无需再买线索",exactValue=True,**info)
    if info.get("repeatBox") and self.audit.get("strongRepeat"):
        locked=self.audit.get("lot_lock") or self.audit.get("lot_pending")
        if locked:
            return out("read",f"第 {locked} 张 · 竞价中","等待确认，勿重复出价或切换",lotPending=locked,**info)
        hit=info["repeatBox"]
        return out("pass","历史箱匹配 · 暂停购买",f'{hit["score"]}/{hit["visible"]} 件吻合 · 历史货值 '+coins(hit["value"]),**info)
    if actionable and not self.audit.get("lot_lock") and not self.audit.get("lot_pending"):
        hit=lookup(self,info)
        mixed=blend(info,hit,self.box if self.box is not None else self.p) if hit else None
        if mixed:
            self.price_axis.remember(info,mixed,(self.view,self.pub[2] if self.pub else None))
            return out("pass","历史箱匹配 · 暂停购买",f'{hit["score"]}/{hit["visible"]} 件吻合 · 历史货值 '+coins(hit["value"]),**info)
    skip_highest=any(k==8001 and not given for k,_,given in rows) and self.skip_highest_card()
    active=(r,quote_ids(phase,rows,self.tiles),self.reach,self.spent or 0,phase)
    ready=(self.box and self.box.get('_purchase',(None,))[0]==active
           and actionable)
    if (phase=='buy' or (phase=='lot' and self.refiner.menu)) and self.refiner.pending(self.key) and not ready:
        locked=self.audit.get('lot_lock') or self.audit.get('lot_pending')
        if locked:
            return out('read',f'第 {locked} 张 · 竞价中','等待确认，勿重复出价或切换',
                       lotPending=locked,refining=True,**info)
        quick=self.refiner.preview(self.key,active)
        if quick and actionable:
            label='初算' if not quick['batches'] else str(quick['batches'])+' 批'
            quick=dict(quick, sparse=[i for i,(k,_,_) in enumerate(rows)
                       if k in active[1] and quick['caps'][active[1].index(k)] is None])
            if len(active[1]) != len(rows):
                caps=dict(zip(active[1],quick['caps']))
                quick=dict(quick,caps=[caps.get(k) for k,_,_ in rows])
            if skip_highest:
                quick=dict(quick,caps=[0 if k==8001 and not given else v
                           for v,(k,_,given) in zip(quick['caps'],rows)])
                quick['sparse']=[i for i in quick['sparse'] if rows[i][0]!=8001]
            gains=[(v-price,-i) for i,(v,(_,price,_)) in enumerate(zip(quick['caps'],rows),1)
                   if v is not None and price is not None]
            hint='按卡片顺序 · 仍在复核'
            if phase=='buy' and len(gains)==len(active[1]) and gains:
                gain,neg_slot=max(gains)
                hint=(f'第 {-neg_slot} 张暂优' if gain>0 else '暂未见正收益')+' · 仍在复核'
            return out('read',label+' · 线索参考值',hint,
                       quickQuote=quick,refining=True,**info)
        note='正在核对剩余两张卡的收益' if info.get('secondPurchase') else '正在核对三张卡的收益，稍后给出购买建议'
        return out('read','复算线索价值',note,refining=True,**info)
    post=self.p
    if post is not None:
        post["_menuPhase"]=phase
    if self.box and self.box.get("_purchase"):
        post=dict(post,_purchase=self.box["_purchase"])
    view=choose(self.bank,post,phase,r,rows,self.reach,self.spent or 0,info,self.tiles,
                skip_highest=skip_highest)
    if self.stream and actionable:
        self.menu_advice.apply(view,(self.key,phase,r,self.reach,self.spent),time.monotonic())
    if phase=='lot':
        return self.lot.publish(view,self.audit)
    return view

 def bid(self,im):
    # Freeze only a confirmed final board. Continue polling the original
    # evidence so neither changing bids nor overlays restart the sampler.
    if self.final_snapshot and self.covered_bid() and self.final_grid is not None:
        change=cv.absdiff(im[105:405,118:478], self.final_grid)
        # Compare against the last scanned board so small cumulative
        # changes cannot hide a late icon. Prices are outside this area.
        if change.mean()>=3 or np.count_nonzero(change>50)>=28:
            self.audit['final_grid_changed']=True
            self.final_snapshot=None
    if self.final_snapshot and self.covered_bid():
        info=self.final_snapshot.copy()
        self.audit.update(self.final_observations)
        if self.stream:
            box=self.stream.poll(self,self.final_evidence,self.p)
            if box and not box["progress"].get("reused"):
                self.box=box
                info.update(q=box["q"],hist=box["_hist"],progress=box["progress"])
                for field in ("ess","layouts"):
                    if field in box:info[field]=box[field]
                self.price_axis.remember(info,box)
                self.freeze_final(info)
        return self.final_view(info,im)

    self.final_snapshot=None
    flag=opener(im)
    self.audit['opening_marker']=flag
    if flag and flag==self.last_initiator and self.initiator is None:
        self.initiator=flag
    self.last_initiator=flag
    step,fee=self.ocr(im,[STEPBOX,FEE])
    self.collection.bid(money(step),step[1])
    self.audit.update(step=money(step))
    if not money(step) or step[1]<.80:
        self.venue_vote=None
        return wait('正在确认终拍场次')
    pending=self.check_venue('bid',money(step))
    if pending and pending['mode']=='stop':return pending
    self.started=True
    cost=self.expense(im,fee)
    self.audit.update(spent=cost,fee_ocr=money(fee))
    stage=min(3,max(self.lastRound,len(self.skill.closed)))
    self.audit['revealed_through']=stage
    self.prepare(im,stage)
    if pending:return pending
    self.final_seen=True
    if cost is not None:self.spent=cost
    info=self.update(im)
    # The previous menu's fee can predate a final purchase.
    info['spent']=cost if cost is not None else self.bid_fee
    if self.lastRound:info['round']=self.lastRound
    if stage and stage<3 and self.hero==2:info['earlyFinal']=True
    if self.issue:
        pending=any(self.audit.get(k) for k in ("mean_pending","board_pending","search_exhausted"))
        if (self.issue==SPARSE or pending) and not info.get("hist") and lookup(self,info):
            return self.final_view(info,im)
        return out('wait','核对格盘中',self.issue,**info)
    if (self.covered_bid() and not self.audit.get('picker_open')
        and self.collection.steps[self.rules.increment]>=2):
        self.final_observations={k:self.audit[k] for k in (
            'skill_categories','skill_counts','point_categories','complete_reveals','random_grades','opponent_skills','revealed_through','spent','step')
            if k in self.audit}
        if self.complete.pending or self.disclosures.review.keys() - self.disclosures.proved.keys():
            # A listed skill category is awaiting its second clean read.
            self.final_grid=None
        else:
            self.freeze_final(info)
    return self.final_view(info,im)

 def freeze_final(self,info):
    self.final_snapshot=info.copy()

 def final_view(self,info,im=None):
    hit=lookup(self,info)
    if not info.get("hist") and not hit:return out("read","正在计算货值","",**info)
    from decision.rush_signal import apply as adjust_rush
    info=info.copy()
    post=self.box if self.box is not None else self.p
    mixed=blend(info,hit,post) if hit else None
    if mixed:
        self.price_axis.remember(info,mixed,(self.view,self.pub[2] if self.pub else None))
    post=mixed or adjust_rush(self,info,post)
    from valuation.position import bid_hist
    decision=info["hist"] if mixed else bid_hist(self,info,post)
    cap=ceiling(decision["mean"],self.rules)
    from decision.auction_edge import quote as edge_quote
    from game_rules import WEALTHY
    edge=None
    if not mixed and self.rules==WEALTHY and not (info.get("partial") or info.get("subsetNote")):
        edge=edge_quote(self.opponents, decision, info.get("round") or self.lastRound)
        if edge:
            from decision.auction_edge import stabilize
            signal=info.get("rushSignal") or {}
            scope=(getattr(self,"key",None),info.get("round") or self.lastRound,
                   tuple(signal.get(k) for k in ("round","seat","hero","cards","shadow")))
            edge,self.edge_state=stabilize(edge,getattr(self,"edge_state",None),scope,time.monotonic())
            cap=edge["cap"]
            info["bidEdge"]=edge
    if not edge:self.edge_state=None
    from decision.bid_preference import apply as apply_preference
    cap=apply_preference(self,info,decision,post,cap)
    price=current_price(im,self.ocr,self.rules) if im is not None else None
    if price:
        info["currentPrice"]=price
        # Use the same full candidate weights as the bid decision.
        if post is not None and post.get("_hist") is info["hist"]:
            key=(price,info.get("spent"),self.rules.entry)
            if self.cover_cache is None or self.cover_cache[0] is not decision or self.cover_cache[1]!=key:
                source=post
                if "_candidates" in decision:
                    v,w=decision["_candidates"]
                    source=dict(v=v,w=w)
                self.cover_cache=(decision,key,break_even(source,price,info.get("spent"),self.rules))
            info["currentCover"]=self.cover_cache[2]
    progress=info.get("progress")
    note=("已稳定 · 继续采样" if progress["stable"] else "继续采样中") if progress else ""
    if edge:
        note=f'{edge["price"]/10000:g}万被跟 {edge["follow"]:.0%} · 获拍均值 {edge["ifWon"]/10000:.1f}万'
    if info.get("rushSignal"):
        a=info["rushSignal"]
        tag="参考" if a.get("shadow") else "抢拍"
        note=f'{a["seat"]}P{tag} {a["delta"]/10000:+.1f}万'+(f' · {edge["price"]/10000:g}万被跟 {edge["follow"]:.0%}' if edge else '')
    if info.get("positionCalibration"):
        note=f'位置校准后 {decision["mean"]/10000:.1f}万'+(' · '+note if note else '')
    if mixed:
        tag="历史箱九成" if info["repeatBox"]["weight"]<1 else "仅历史箱估值"
        note=f'{tag} · {hit["score"]}/{hit["visible"]} 件吻合 · 历史货值 '+coins(hit["value"])
    from box_stream import sampling_warning, guard_bid_raise
    cap=guard_bid_raise(self,info,cap)
    warning=sampling_warning(info,getattr(self,"audit",{}).get("sampling") or {})
    if warning:
        info["samplingWarning"]=warning
        note=warning+" · "+note
    preference=info.get("bidPreference")
    if info.get("heldRaise"):
        note=warning
    elif preference:
        note=preference["label"]+" · 原上限 "+coins(preference["base"])+(" · "+note if note else "")
    return out("read","最高出价 "+coins(cap) if cap else ("建议停手" if edge or preference or info.get("heldRaise") else "低于起拍价"),note,cap=cap,**info)
