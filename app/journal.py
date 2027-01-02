"""Per-share, local-only journal. Board crops stored separately. No raw text, HTTP headers or credentials."""
import datetime as dt
import json,os,re,secrets,time
from functools import lru_cache
from pathlib import Path
from log_storage import compress_closed, open_log, locate
from profile_mode import PROFILE
from settlement import FinalValue,outcome
import grid_archive
from game_rules import PUBLIC, WEALTHY, VENUES, recorded_venue
from viewer_version import JOURNAL_VERSION, identity

ROOT=PROFILE/"logs"
NAME=re.compile(r'[0-9]{8}-[0-9]{6}-[0-9a-f]{8}')
ACTIONS={'shown','hold','budget','slow','frozen','muted','ratio','withdraw','detached','stale','pin','unpin','resume','retry','frame_error'}
ENDS={'manual','settle','round_reset','timeout','disconnected','closed','error','replaced','idle','shutdown'}
def encode(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def board_view(tiles):
    # Only visible geometry and identified categories. No screen pixels.
    return [[t.get(k) for k in ('x','y','w','h','q','c','region')] for t in tiles]
def intfield(x,maximum=1000000):
    return type(x) is int and 0<=x<=maximum

class Journal:
    def __init__(self,folder=None):
        self.folder=ROOT if folder is None else Path(folder)
        self.file=None;self.id=None;self.failed=False;self.seq=0
        self.state=None;self.model=None;self.phase=None
        self.coverage=None;self.by_venue={};self.round_error=False
        self.grids=None;self.grid_stats=None
        self.pending=[]
        self._opening=None
        self.writer=None
        self.monitor=False;self.recorder=None
        self.hardware=None;self.benchmark=None
        self.bid_tape=None
    def defer_finish(self,reason):
        """Transfer this match's handles to one serial writer. No reader or UI lock in the job."""
        if not self.file:return
        from concurrent.futures import ThreadPoolExecutor
        from copy import copy
        if self.writer is None:
            self.writer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='settlement')
        self.stop_monitor()
        job=copy(self)
        job.pending=[];job.writer=None;job.by_venue={};job.coverage=None
        job.finished_ms=round(1000*(time.monotonic()-self.tick))
        self.pending.append(self.writer.submit(job.finish,reason))
        if self._opening is not None and reason != "shutdown":
            # No active reader owns this ledger after the match ends.
            self.coverage = None
            self.warm_opening(self.pending[-1])
        self.file=self.grids=self.collection=self.bid_tape=self.settlement_image=None
    def collect(self):
        # Only the capture thread updates history. A late receipt can be
        # learned on the next bind but never changes an in-progress prior.
        while self.pending and self.pending[0].done():
            future=self.pending.pop(0)
            try:
                result=future.result()
                if not result['ok']:self.round_error=True
                sample=result.get('sample')
                if sample and recorded_venue(sample) in self.by_venue:
                    self.by_venue[recorded_venue(sample)].add(sample)
                if sample and self.id==sample.get('id'):
                    self.last_stock=sample.get('stock')
            except Exception:
                self.round_error=True
    def begin(self,reader=None):
        self.collect()
        self.finish('replaced')
        self.grids=None;self.grid_stats=None
        self.settlement_image=grid_archive.SettlementImage() if os.getenv("AUCTION_SAVE_IMAGES")=="1" else None
        self.collection=getattr(reader,'collection',None);self.last_stock=None
        self.seq=0;self.failed=False;self.state=None;self.model=None;self.phase=None
        self.tick=time.monotonic();self.round_error=False
        self.bid_tape=None
        self.jump=None
        date=dt.datetime.now().astimezone()
        self.id=date.strftime('%Y%m%d-%H%M%S-')+secrets.token_hex(4)
        try:
            self.folder.mkdir(mode=0o700,parents=True,exist_ok=True)
            self.file=(self.folder/(self.id+'.jsonl')).open('x',encoding='utf-8',buffering=1)
            self.write('start',id=self.id,date=date.isoformat(timespec='milliseconds'),schema=1,managed=True,version=JOURNAL_VERSION,**identity())
        except OSError:self.failed=True
        if not self.failed and os.name=="nt" and os.getenv("AUCTION_HARDWARE")!="0":
            try:
                from hardware import Monitor
                from contour_v2 import decoder
                self.hardware=Monitor(self.tick)
                self.cuda_base=decoder.grid_cuda_calls
                self.vision_state=None
                if self.benchmark:self.write('benchmark',metrics=self.benchmark)
                self.flush_hardware()
            except Exception:
                if self.hardware:self.hardware.stop.set()
                self.hardware=None
        if self.monitor and not self.failed and os.name=="nt":
            try:
                from perf_log import Recorder
                self.recorder=Recorder(self.folder,self.id,self.tick,JOURNAL_VERSION)
            except Exception:
                self.recorder=None
        if reader is not None and hasattr(reader,'venue'):
            self.coverage=None
            reader.venue_loader=self.bind
        else:
            # Legacy offline callers may start a public-only journal before
            # providing the reader. Live readers always bind on confirmation.
            self.bind(reader,PUBLIC)
        return self.status()
    def warm_opening(self, settlement=None):
        """One serial owner reads history once, then folds in completed games."""
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        from valuation.bank import Bank

        if self._opening is None:
            self._preparer = ThreadPoolExecutor(1, thread_name_prefix="opening")
            self._history = Journal(self.folder)
        elif settlement is None:
            return
        history = self._history
        cutoff = dt.datetime.now().strftime("%Y%m%d-%H%M%S")

        def build():
            start = time.perf_counter()
            if not history.by_venue:
                from round_log import Coverage
                ledgers = {name: Coverage(rules) for name, rules in VENUES.items()}
                # The wealthy ledger also initializes the historical box index.
                others = tuple(c for name, c in ledgers.items() if name != WEALTHY.name)
                ledgers[WEALTHY.name].train_before(history.folder, cutoff, others)
                history.by_venue = ledgers
            if settlement is not None:
                sample = settlement.result().get("sample")
                ledger = history.by_venue.get(recorded_venue(sample)) if sample else None
                if ledger is not None:
                    ledger.add(sample)
            history.id = cutoff
            prepared = {}
            for rules in VENUES.values():
                target = SimpleNamespace(bank=Bank(room=rules.name))
                history.bind(target, rules)
                prepared[rules.name] = history.coverage, target
            return cutoff, prepared, round(1000*(time.perf_counter()-start))

        self._opening = self._preparer.submit(build)

    def opening_status(self):
        job = self._opening
        if not job or not job.done() or job.cancelled() or job.exception():
            return {"historyReady": False}
        _, prepared, _ = job.result()
        ledger, target = prepared[WEALTHY.name]
        index = ledger.repeat_index
        edge = getattr(target.opponents, "auction_edge", None)
        model = dict(through=str(ledger.seed["end"]),
                     pressure=target.bank.pressure["n"], items=target.bank.prior_sample[0],
                     bids=edge[1] if edge else 0) if ledger.seed is not None else None
        return {"historyReady": True, "repeatBoxes": len(index.boxes) if index else 0,
                "openingRooms": list(prepared), "wealthyPrior": model}

    def prepare_opening(self, reader):
        # Freeze one choice at venue confirmation. Never wait for disk I/O,
        # and never swap priors during a live game.
        self.warm_opening()
        key = self.id
        def load(current, rules):
            if current is not reader or self.id != key:
                return False
            future = self._opening
            if future.done():
                try:
                    cutoff, prepared, elapsed = future.result()
                    ledger, target = prepared[rules.name]
                except Exception as exc:
                    current.audit["openingError"] = type(exc).__name__
                else:
                    if cutoff <= key[:15]:
                        self.coverage = ledger
                        current.audit["openingMs"] = elapsed
                        current.audit["openingSource"] = "cached"
                        for name in ("bank", "bias", "opponents", "rates", "room_values",
                                     "position_model", "repeat_index", "hourly_rate"):
                            setattr(current, name, getattr(target, name, None))
                        current.sync_reach()
                        return
            from round_log import Coverage
            current.audit["openingSource"] = "base"
            base = Journal(self.folder)
            base.id = key
            base.by_venue[rules.name] = Coverage(rules)
            if rules == WEALTHY:
                from wealthy_prior import before
                base.by_venue[rules.name].seed = before(key)
            base.bind(current, rules, opening_base=True)
            self.coverage = base.coverage
        reader.venue_loader = load

    def bind(self,reader,rules,*,size_learning=True,opening_base=False):
        # No history is installed before the room is confirmed. A fresh
        # match binds all ledgers and all calibration caches as one unit.
        self.collect()
        from round_log import Coverage
        if self.coverage and self.coverage.rules==rules:
            self.by_venue[rules.name]=self.coverage
        if rules.name not in self.by_venue:
            ledger=Coverage(rules)
            if not self.failed:ledger.train_before(self.folder,self.id)
            self.by_venue[rules.name]=ledger
        self.coverage=c=self.by_venue[rules.name]
        if reader is None:return
        from decision.hourly import load as load_rate
        reader.repeat_index=c.repeat_index
        reader.hourly_rate=load_rate(self.folder,self.id) if rules==WEALTHY else None
        reader.position_model=None
        reader.bias=c.bias.predictive(self.id)
        seed = c.seed if rules == WEALTHY else None
        reader.opponents=c.market.before(self.id, seed) if seed is not None else c.market.before(self.id)
        reader.rates=c.transitions.before(self.id,rules.name)
        reader.room_values=c.prices.before(self.id)
        if hasattr(getattr(reader,'bank',None),'set_proxies'):
            # Restore the original simulator for the opening E denominator
            # on rebind. Each new layout identity isolates proposal caches.
            from size_shadow import reset_size
            reset_size(reader.bank)
            from valuation.pressure import bind_default
            bind_default(reader, self.id)
            c.items.before(self.id,rules.name).apply(reader.bank)
            from valuation.box_law import bind as bind_law
            bind_law(reader.bank,c.items,self.id,rules.name)
            reader.bank.tail_history=c.tails.before(self.id)
            reader.bank.clue_paths = tuple(c.clue_paths[k] for k in sorted(c.clue_paths)
                                           if k[:15] < self.id[:15])[-96:]
            reader.bank.__dict__.pop("empirical_prior", None)
            reader.bank.__dict__.pop("hybrid_rows", None)
            if seed is not None:
                from wealthy_prior import apply
                apply(seed,reader)
            if rules==WEALTHY and (not opening_base or seed is not None) and os.environ.get("AUCTION_WEALTHY_PRIOR") != "hybrid":
                from valuation.empirical import Empirical
                verified = c.prices.verified_before(self.id)
                if seed is not None and not c.prices.rows and not c.items.data:
                    reader.bank.empirical_prior = Empirical(seed["empirical"],seed["scale"])
                else:
                    if seed is not None:
                        verified = (*seed["verified"], *verified)
                    reader.bank.empirical_prior = Empirical.prepare(reader.bank, reader.room_values, verified)
            if rules==WEALTHY and (not opening_base or seed is not None) and os.environ.get("AUCTION_WEALTHY_PRIOR") != "E":
                reader.bank.hybrid_rows=tuple(row for k,row in sorted(c.hybrid_rows.items()) if k[:15]<self.id[:15])
                if seed is not None:
                    reader.bank.hybrid_rows = seed["hybrid"] + reader.bank.hybrid_rows
            reader.bank.joint_temperature = False
            if rules==WEALTHY and size_learning:
                from size_shadow import learn
                keys = learn(reader.bank,c.items,self.id,seed)
                reader.bank.joint_temperature = bool(
                    (keys or seed is not None) and self.id[:15] > "20261219-000000"
                    and hasattr(reader.bank, "empirical_prior")
                    and hasattr(reader.bank, "hybrid_rows")
                )
        if hasattr(reader,'sync_reach'):reader.sync_reach()
    def status(self):
        result={'id':self.id,'ok':not self.failed and not self.round_error}
        if self.pending:result['saving']=len(self.pending)
        pending=self.grids.status() if self.grids else self.grid_stats
        if pending:result['grid']=pending
        return result
    def write(self,event,**kw):
        if not self.file or self.failed:return
        try:
            record=dict(event=event,t=kw.pop('t',round((time.monotonic()-self.tick)*1000)),**kw)
            self.file.write(encode(record)+'\n')
        except (OSError,ValueError,TypeError,OverflowError):
            self.failed=True
    def ui(self,header):
        # Fixed vocabulary, bounded integers. Client strings never enter the log.
        if not self.file or not header or len(header)>4096:return
        try:events=json.loads(header)
        except (ValueError,RecursionError):return
        if not isinstance(events,list):return
        for row in events[:40]:
            if not isinstance(row,list) or len(row)!=6:continue
            seq,action,client_ms,delay,pip,skips=row
            if type(action)!=str or action not in ACTIONS:continue
            if not (intfield(seq,self.seq) and intfield(client_ms,1100000) and intfield(delay,60000)
                    and intfield(pip,1) and intfield(skips)):continue
            self.write('display',seq=seq,action=action,client_ms=client_ms,latency=delay,pip=bool(pip),skipped=skips)
    def frame(self,reader,out,im=None,detected=None):
        if self.hardware:self.flush_hardware()
        self.seq+=1
        if not self.file:return
        stamp=round((time.monotonic()-self.tick)*1000)
        if self.recorder:
            self.recorder.mark(self.seq,reader.phase,reader.lastRound,out.get("ms"),reader.audit,out)
            if self.recorder.error:reader.audit["monitor_error"]=self.recorder.error
        phase=reader.phase if detected is None else detected
        if phase=='idle' and reader.phase=='gift':phase='gift'
        probe=reader.audit.get("giftProbe") if im is not None else None
        if os.getenv("AUCTION_SAVE_IMAGES")=="1" and im is not None and (phase in grid_archive.PHASES or probe):
            try:
                if self.grids is None and not self.grid_stats:
                    self.grids=grid_archive.Writer(self.folder,self.id)
                if self.grids is not None:
                    a=reader.audit
                    flag=grid_archive.tag({'observed':a,'issue':reader.issue},out)
                    r=a.get('round') or reader.lastRound or 0
                    if phase in grid_archive.PHASES:
                        self.grids.submit(self.seq,stamp,phase,r,im,flag,grid_archive.suspect_cells(a),
                                          getattr(reader,'grid_input',None))
                    if probe:
                        self.grids.gift(self.seq,stamp,r,im,probe)
            except Exception as exc:
                if self.grids is None:self.grid_stats=dict(error=type(exc).__name__,dropped=1,saved=0,seen=1)
                else:self.grids.dropped+=1
        if self.failed:return
        try:
            # Identical values refer to the preceding full snapshot. Timing is
            # stored even for repeated reads so long freezes can be reconstructed.
            phase=reader.phase
            if self.collection is None:self.collection=getattr(reader,'collection',None)
            state=dict(phase=phase,round=reader.lastRound,role=reader.role,hero=reader.hero,
                       reach=reader.reach,observed=reader.audit,room=reader.room,
                       issue=reader.issue,facts=dict(reader.facts),closed=reader.skill.closed,
                       tiles=reader.tiles)
            if getattr(reader,"repeat_index",None) is not None:
                state["repeatBoxes"]=len(reader.repeat_index.boxes)
            post = getattr(reader, "p", None) or {}
            if post.get("layoutRecovery"):
                state["layoutRecovery"] = post["layoutRecovery"]
            if post.get("pressure") or post.get("pressureDraws"):
                state["pressure"] = post.get("pressure")
                state["pressureDraws"] = post.get("pressureDraws",0)
            issue = getattr(getattr(reader,"bank",None),"pressure_error",None)
            if issue:
                state["pressureError"] = issue
            law=getattr(getattr(reader,"bank",None),"box_training",None)
            if law:
                state["boxLawTraining"]=law["n"]
                post=getattr(reader,"p",None) or {}
                published = getattr(reader,"box",None) or {}
                source = published if published.get("progress",{}).get("batches") else post
                if source.get("preference"):
                    state["pricePreference"]=source["preference"]
                state["boxLawApplied"]=bool(post.get("boxLaw") or (post.get("openingDraws") or {}).get("boxLaw"))
            if phase=='bid' and im is not None and out.get('currentPrice') and not out.get('error'):
                try:
                    from recognition.seats import BidTape
                    if self.bid_tape is None:
                        self.bid_tape=BidTape()
                    state['seatVision']=self.bid_tape.observe(im,out['currentPrice'])
                except Exception as exc:
                    state['seatVision']=dict(error=type(exc).__name__)
            if phase=='lot' and im is not None and not out.get('error'):
                # A failed optional badge read must not interrupt the match journal.
                try:
                    from recognition.seats import observe
                    state['seatVision']=observe(im,phase)
                    if getattr(reader,"rush_frames",None) is not None and reader.audit.get("offers"):
                        reader.rush_frames.append(dict(t=stamp,state=dict(phase="lot",
                            observed=dict(round=reader.audit.get("round"),
                                offers=[dict(id=c.get("id")) for c in reader.audit["offers"]]),
                            seatVision=state["seatVision"])))
                except Exception as exc:
                    state['seatVision']=dict(error=type(exc).__name__)
            if hasattr(reader,'venue'):
                state.update(venue=reader.venue,venueConflict=reader.collection.conflict)
            elif self.coverage and reader.room:
                state['venue']=self.coverage.rules.name
            out.pop('rivalJump',None)
            if (phase=='bid' and state.get('venue')==WEALTHY.name and state['room']
                    and not state.get('venueConflict')):
                try:
                    from decision.jump import CUTOFF, Live
                    if self.id[:15] > CUTOFF:
                        if self.jump is None:
                            self.jump=Live()
                        seat=None
                        if (state.get('seatVision') or {}).get('ranksKey') is not None:
                            seat=self.bid_tape.leader(self.bid_tape.current)
                        forecast=self.jump.observe(stamp,state,out,seat,
                            getattr(reader,'rush_frames',()),getattr(reader,'rush_awards',()))
                        if forecast:
                            out['rivalJump']=forecast
                except Exception as exc:
                    state['jumpError']=type(exc).__name__
            else:
                self.jump=None
            if self.coverage and state.get("venue",PUBLIC.name)==self.coverage.rules.name:
                score=self.coverage.describe(out)
                if score:out['calibration']=score
            model={k:v for k,v in out.items() if k not in ('ms','uiBoard')}
            changes={}
            if state!=self.state:changes['state']=state
            if model!=self.model:changes['model']=model
            self.write('frame',seq=self.seq,t=stamp,ms=out['ms'],**changes)
            self.state=state;self.model=model;self.phase=phase
        except (AttributeError,TypeError,ValueError,OverflowError):self.failed=True
    def flush_hardware(self,final=False):
        from contour_v2 import decoder
        from hardware import vision
        for t,metrics in self.hardware.drain():
            self.write('hardware',t=t,metrics=metrics)
            self.vision_state=None
        state=(decoder.backend is not None,decoder.cuda_error,decoder.grid_cuda_calls>self.cuda_base)
        if final or state!=self.vision_state:
            self.write('hardware',metrics=vision(decoder,self.cuda_base))
            self.vision_state=state

    def stop_monitor(self):
        if self.hardware:
            self.hardware.stop.set()
            self.flush_hardware(True)
            self.hardware=None
        if self.recorder:
            self.recorder.stop.set()
            self.recorder=None
    def finish(self,reason):
        self.stop_monitor()
        sample=None
        if self.file:
            if self.grids is not None:
                self.grid_stats=self.grids.finish()
                self.grids=None
            if self.bid_tape is not None:
                try:
                    self.write('bidLeaders',values=self.bid_tape.leaders())
                    self.write('bidAttempts',values=self.bid_tape.decode())
                except Exception as exc:
                    self.write('bidAttempts',values=[],error=type(exc).__name__)
                finally:
                    self.bid_tape=None
            self.write('end',t=getattr(self,'finished_ms',round(1000*(time.monotonic()-self.tick))),reason=reason if reason in ENDS else 'manual',frames=self.seq,grid=self.grid_stats)
            try:
                self.file.flush()
                os.fsync(self.file.fileno())
            except OSError:self.failed=True
            try:self.file.close()
            except OSError:self.failed=True
            self.file=None
            path=self.folder/(self.id+'.jsonl')
            if not self.failed:
                try:
                    from round_log import save
                    sample=save(path,self.collection)
                    if sample:self.last_stock=sample.get('stock')
                    if sample and recorded_venue(sample) in self.by_venue:
                        self.by_venue[recorded_venue(sample)].add(sample)
                except Exception:
                    # A damaged journal cannot abort live recognition.
                    self.round_error=True
            if self.folder == ROOT:
                if not self.failed:
                    try:
                        compress_closed(path)
                    except Exception:
                        # Retain the plain journal if compression or verification fails.
                        pass
                try:
                    trim_history(self.folder, self.id)
                except OSError:
                    pass
        if getattr(self, "settlement_image", None) is not None:
            try:
                self.settlement_image.save(self.folder,self.id)
            except Exception as err:
                self.grid_stats = dict(self.grid_stats or {}, error="settlement:"+type(err).__name__)
            self.settlement_image = None
        result=self.status()
        if hasattr(self,'finished_ms'):result['sample']=sample
        return result

def paths(folder=None):
    directory=Path(folder) if folder else ROOT
    # Prefer the original if a crash left both representations behind.
    files = {p.stem: p for ext in ("*.zst", "*.jsonl") for p in directory.glob(ext)
             if NAME.fullmatch(p.stem) and not p.is_symlink() and p.is_file()}
    return [files[key] for key in sorted(files, reverse=True)]

@lru_cache(maxsize=1024)
def managed_log(path, size, modified_ns):
    # Cache only the ownership flag. Reopening 500 compressed streams after every
    # settlement would make cleanup more expensive than compressing the new match.
    with open_log(path) as (stream, _):
        header = json.loads(stream.readline(4096))
    return (isinstance(header, dict) and header.get("event") == "start"
            and header.get("id") == path.stem and header.get("managed") is True)


def trim_history(folder, latest, count=500, budget=128*1024*1024):
    """Only rotate our own detailed journals. Legacy files and learning data stay intact."""
    files = paths(folder)
    if len(files) <= count and sum(p.stat().st_size for p in files) <= budget:
        return
    used = kept = 0
    expired = False
    for path in files:
        try:
            stat = path.stat()
            size = stat.st_size
            if not managed_log(path, size, stat.st_mtime_ns):
                continue
            expired = expired or kept >= count or used + size > budget
            # Do not remove an active writer or the original of a failed compression.
            if expired and (path.stem < latest or (path.stem == latest and path.suffix == ".zst")):
                path.unlink()
                continue
            kept += 1
            used += size
        except (OSError, ValueError, RecursionError):
            continue

def records(path):
    with open_log(path) as (stream, size):
        for line in stream:
            size -= len(line)
            try:row=json.loads(line.decode("utf-8", errors="replace"))
            except (ValueError,RecursionError):continue
            if isinstance(row,dict):yield row
        if path.suffix == ".zst" and size != 0:
            raise ValueError("truncated journal")
def replay(path,full=False,include_board=False):
    state={};model={};rows=[];frames=0;prev=None;last_ms=0;receipt=None;errors=0
    result={'id':path.stem,'end':'interrupted','rows':rows}
    tracker=FinalValue();settle_frames=0;bid_floor=0
    for record in records(path):
        kind=record.get('event')
        ms=record.get('t',0);last_ms=ms
        if kind=='start':result['date']=record['date']
        elif kind=='bidLeaders' and full:result['leaders']=record.get('values',[])
        elif kind=='bidAttempts' and full:result['attempts']=record.get('values',[])
        elif kind=='end':
            result['end']=record['reason']
            if record.get('grid'):result['gridStats']=record['grid']
        elif kind=='frame':
            state=record.get('state',state);model=record.get('model',model)
            seq=record['seq'];frames+=1
            if state.get('phase')=='bid':
                observed=state.get('observed',{})
                if observed.get('accepted') and type(observed.get('highest'))==int:
                    bid_floor=max(bid_floor,observed['highest'])
            if state.get('phase')=='settle':
                observed=state.get('observed',{})
                tracker.feed(ms,observed,observed.get('receipt_floor') or 0,bid_floor)
                settle_frames+=1
            if include_board and model.get('q') and state.get('tiles') and not state.get('issue'):
                model=dict(model,uiBoard=board_view(state['tiles']))
            elif include_board and 'uiBoard' in model:
                model={k:v for k,v in model.items() if k!='uiBoard'}
            if model.get('receipt'):receipt=model['receipt']
            if state.get('observed',{}).get('inventory'):result['inventory']=state['observed']['inventory']
            if model.get('initiator'):result['initiator']=model['initiator']
            if model.get('error'):errors+=1
            key=(state.get('phase'),state.get('round'),model.get('title'),model.get('reason'),
                 model.get('highest'),model.get('remaining'),model.get('cap'),model.get('q'),
                 model.get('cards'),model.get('clueLog'),(model.get('timePlan') or {}).get('action'),model.get('skill'),model.get('rare'),model.get('regions'),model.get('reveal'),model.get('feeSource'),model.get('rush'),model.get('anchors'),state.get('facts'))
            if full or prev!=key:
                prev=key
                row=dict(t=ms,seq=seq,phase=state.get('phase'),round=state.get('round'),
                    ms=record['ms'],display='unknown',model=model)
                if full:row['state']=state
                rows.append(row)
        elif kind=='display':
            flag=record['action']
            if flag in ('pin','unpin','resume','detached','retry','frame_error'):continue
            seq=record['seq']
            if rows and rows[-1]['seq']==seq and rows[-1].get('display')=='unknown':
                rows[-1].update(display=flag,latency=record['latency'])
            elif (not rows or rows[-1].get('display')!=flag or full) and seq<=frames:
                rows.append(dict(t=ms,seq=seq,phase=state.get('phase'),display=flag,
                    latency=record['latency'],model=model))
    if include_board:
        try:
            summary=json.loads((path.parent/'rounds'/(path.stem+'.json')).read_text(encoding='utf8'))
            if summary.get('id')==path.stem:
                from stock import legacy
                stock=summary.get('stock') or legacy(summary)
                if stock.get('items') or stock.get('frames'):result['stock']=stock
        except (OSError,ValueError,KeyError,TypeError,AttributeError):pass
    gross=outcome(receipt,tracker,result['end'])
    return dict(result,frames=frames,receipt=receipt,errors=errors,duration=last_ms,
                settlementFrames=settle_frames,valuation=gross,
                settlementStatus=(gross['source'] if gross else 'unstable' if settle_frames else 'no_screen'))

if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description='按顺序回看本机逐局日志')
    cli.add_argument('game',nargs='?',default='latest')
    cli.add_argument('--full',action='store_true',help='展开每帧的识别状态')
    cli.add_argument('--list',action='store_true')
    args=cli.parse_args()
    files=paths()
    if args.list:print('\n'.join(p.stem for p in files))
    else:
        path=next((p for p in files if args.game in ('latest',p.stem)),None)
        if path is None:cli.error('没有找到该局记录')
        print(encode(replay(path,args.full)))

