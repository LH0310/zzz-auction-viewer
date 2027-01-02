"""Paired same-room policy rollouts from current posterior, never the actual receipt.
The opponent response and future clues are scenarios, not learned game rules.
"""
import numpy as np
from game_rules import rules_for, PUBLIC, STEP, START, WEALTHY
from decision.hourly import choose
from continuation import path
# Anonymized public-room latest visible bids in the current cohort.
# A weak market prior, not the opponents' private caps.
from decision.market import MARKET,willingness
FUTURE_FEE=PUBLIC.rush_third
TRIALS=768


def bids(caps,opener,order):
    """Resolve an ascending auction. One seat acts per tick. Fixed-budget
    bidders rotate, and an assumed automatic opener has four actions left."""
    n=len(opener);idx=np.arange(n)
    top=np.where(opener>=0,START,0)
    left=np.full((n,4),5,dtype=int)
    lead=opener.copy();active=lead>=0
    left[idx[active],lead[active]]-=1
    cursor=np.where(active,(lead+1)%4,order)
    for _ in range(20):
        minimum=np.where(top,top+STEP,START)
        ready=(caps>=minimum[:,None])&(left>0)&(np.arange(4)!=lead[:,None])
        live=ready.any(1)
        if not live.any():break
        offset=np.where(ready,(np.arange(4)-cursor[:,None])%4,4)
        seat=offset.argmin(1);amt=left[idx,seat]
        spare=np.maximum(0,(caps[idx,seat]-minimum)//STEP-2*(amt-1))
        jump=np.where(amt<=1,0,np.minimum(2,spare//np.maximum(1,amt)))
        top=np.where(live,minimum+jump*STEP,top)
        left[idx[live],seat[live]]-=1
        lead=np.where(live,seat,lead);cursor=(seat+1)%4
    return top,lead,left[:,0]

def settle(value,top,lead,cost):
    # Overpayment rebate uses the winning price only. Fees are sunk even on a loss.
    return np.where(lead==0,value-top,np.maximum(0,top-value)//4)-cost

def condition(values,w,signal,blocks):
    # Out-of-fold conditional means. Never use the held-out box to bid.
    edges=np.unique(np.quantile(signal[w>0],[.25,.5,.75]))
    groups=np.searchsorted(edges,signal)
    answer=np.zeros(len(values))
    for fold in range(4):
        train=blocks!=fold
        for g in np.unique(groups):
            loc=(groups==g)&~train
            if not np.any(loc):continue
            sub=train&(groups==g);mass=w[sub].sum()
            if mass<.035:sub=train
            ix=np.flatnonzero(sub)
            if not len(ix) or not w[ix].sum():continue
            answer[loc]=np.average(values[ix],weights=w[ix])
    return answer

def compare(p,bank,round_no,fee,spent,cash,reach=None,remielle=None,n=TRIALS,card_option=0,*,rate=None,rescore=None):
    if p.get("solver") == "empirical":
        p = p.get("openingDraws")
        if p is None:
            return None
    if (round_no not in (2,3) or not fee or spent is None or cash is None or
        p.get('layouts',p['ess'])<12 or p['ess']<32):return None
    rules=rules_for(p)
    spent+=rules.entry
    live=p.get('opponents') is not None and (remielle is not True or rules!=PUBLIC)
    if live and n==TRIALS:n=4*TRIALS
    v,w=p['v'],p['w'];src=p['source']
    rng=np.random.default_rng(123560+round_no)
    draws=np.searchsorted(w.cumsum(),(np.arange(n)+.5)/n)
    rng.shuffle(draws)
    price=v[draws]
    block=(np.arange(len(v))//(12 if 'layouts' in p else 1))%4
    base=float(v@w)
    # Simple strata proxy the next free skill, an extra private clue,
    # and one additional public clue. No assumed future paid purchases.
    later=np.full(n,base,dtype=float)
    if round_no==2 and p.get('closed')=='CB':
        shape=bank.shape_value['A'][src.ids].sum(1)
        later=.25*base+.75*condition(v,w,shape,block)[draws]
    guesses=[]
    for k in [8001,8204,8201,8302]:
        x=src.signal(k)
        if k in p['seen'] or np.unique(x[w>0]).size<=1:continue
        guesses.append(condition(v,w,x,block)[draws])
    private=np.zeros(n);public=np.zeros(n)
    if guesses:
        pool=np.stack(guesses+[np.full(n,base)])
        for change in (private,public):
            change[:]=.45*(pool[rng.integers(len(pool),size=n),np.arange(n)]-base)
    # Common random numbers for the direct rush, next-round rush and wait.
    prob=path(reach)
    stop=rng.random((n,2))>np.array([prob[round_no-1],prob[2]])
    if live:
        return market_compare(p,round_no,fee,spent,cash,prob,stop,price,base,later,private,public,card_option,remielle,
                              rate if rules==WEALTHY else None,rescore=rescore)
    rival=rng.integers(1,4,size=n)
    order=rng.integers(0,4,size=n)
    reference=rng.choice(MARKET,size=n)[:,None]
    discount=rng.integers(0,6,size=(n,3))*STEP
    discount[:,0]=0
    start=np.maximum(START,reference-discount)
    residual=rng.normal(0,52000,(n,3))
    noisy_value=np.maximum(START,price[:,None]+residual)
    late_role=np.full(n,remielle,dtype=bool) if remielle is not None else np.zeros(n,bool)
    scenario=[]
    plans=['now','third','wait'] if round_no==2 else ['now','wait']
    for response in (.18,.45,.72):
        result={}
        for plan in plans:
            if plan=='now':
                when=np.full(n,round_no);pay=np.full(n,fee);lead=np.zeros(n,dtype=int)
                estimate=base+private
            else:
                skipped=stop[:,0]
                if plan=='third':
                    when=np.where(skipped,2,3)
                    pay=np.where(skipped,0,FUTURE_FEE)
                    lead=np.where(skipped,rival,0)
                else:
                    when=np.where(skipped,round_no,np.where((round_no==2)&stop[:,1],3,4))
                    pay=np.zeros(n,dtype=int)
                    lead=np.where(when<4,rival,-1)
                estimate=np.where(when==2,base,later)+np.where(lead==0,private,0)+np.where(when==4,public,0)
            # A later auction gives rivals a better signal. Allow a costly
            # early rush itself to signal enthusiasm and move some bids up.
            precision=.38+response*((when[:,None]-2)*.5)
            mix=np.broadcast_to(precision,(n,3)).copy()
            mix[:,0]+=np.where(late_role&(when==4),.24,0)
            mix=np.minimum(.95,mix)
            rival_cap=willingness(start,base,noisy_value,when[:,None],mix)
            rival_cap+=np.where((lead==0)[:,None],(1-response)*STEP,0)
            # The simulated future auction uses a mean-price proxy. Charges
            # reduce liquid cash and final net but are not a second haircut.
            own=np.maximum(0,np.minimum(cash-pay,estimate))
            caps=np.column_stack((own,rival_cap)).astype(int)//STEP*STEP
            top,buyer,left=bids(caps,lead,order)
            net=settle(price,top,buyer,spent+pay)
            result[plan]=(net,buyer==0,top,pay,left)
        scenario.append(result)
    def summary(arms):
        net,won,top,pay,left=arms
        return dict(net=round(float(net.mean())),win=round(float(won.mean()),4),
                    loss=round(float((net<0).mean()),4),price=round(float(top.mean())),
                    fee=round(float(pay.mean())),out=round(float((left==0).mean()),4))
    # Average before choosing. The hidden type of opponent is not known
    # to the player and must not be used to cherry-pick a different future.
    if cash<START+FUTURE_FEE and 'third' in plans:plans.remove('third')
    scores={name:summary(tuple(np.concatenate([arms[name][j] for arms in scenario])
                               for j in range(5))) for name in plans}
    future=max(plans[1:],key=lambda k:sum(a[k][0].mean() for a in scenario))
    paired=np.mean([a['now'][0]-a[future][0] for a in scenario],axis=0)-card_option
    scale=min(n,p.get('layouts',p['ess']),p['ess'])
    noise=int(round(paired.std()/np.sqrt(scale)))
    deltas=[round(float((a['now'][0]-a[future][0]).mean())-card_option) for a in scenario]
    take=cash>=START+fee and paired.mean()>0
    return dict(round=round_no,fee=fee,futureFee=FUTURE_FEE if round_no==2 else None,
        reach=prob[round_no-1],nextReach=prob[2],remielle=remielle,plans=scores,draws=n,delta=round(float(paired.mean())),cardOption=card_option,
        range=[min(deltas),max(deltas)],noise=noise,close=bool(abs(paired.mean())<=noise),sensitive=bool(min(deltas)<0<max(deltas)),take=bool(take),
        choice='now' if take else future,
        label='可考虑抢拍' if take else ('等第三轮再算' if future=='third' else '暂不抢拍'))


def market_compare(p,r,fee,spent,cash,prob,interruption,price,base,later,private,public,card_option,remielle,rate=None,*,rescore=None):
    """Score all plans with the same response model as the final auction.
    A future signal, never the simulated truth, selects the bidding policy.
    Use paired scenarios. +/- one fitted logit standard error is a sensitivity
    check and has no extra weight in the point recommendation.
    """
    from decision.strategies import rollout
    rules=rules_for(p)
    n=len(price)
    allrows=np.ones(n,dtype=bool)
    branches={'now':[(allrows,r,fee,'self',base+private)]}
    stop=interruption[:,0]
    early=[(stop,r,0,'rival',base if r==2 else later)]
    wait=~stop
    if r==2:
        if cash>=rules.start+rules.rush_third:
            branches['third']=early+[(wait,3,rules.rush_third,'self',later+private)]
        early.append((wait&interruption[:,1],3,0,'rival',later))
        wait=wait&~interruption[:,1]
    branches['wait']=early+[(wait,4,0,'open',later+public)]
    scores={};sims=[]
    for shock in (0.,-1.,1.):
        sim={}
        for name,plans in branches.items():
            sample=np.zeros((6,n))
            for ix,stage,pay,opening,estimate in plans:
                if not ix.any():continue
                predicted=np.broadcast_to(estimate,(n,))[ix]
                sample[:5,ix]=np.array(rollout(p,stage,cash-pay,opening,shock,predicted,price[ix],spent+pay))
                sample[5,ix]=pay
            sim[name]=sample[0]
            if not shock:
                net,win,loss,top,out,cost=sample.mean(1)
                scores[name]=dict(net=round(net),win=round(float(win),4),loss=round(float(loss),4),
                                  price=round(top),fee=round(cost),out=round(float(out),4))
        sims.append(sim)
    means={k:float(net.mean()) for k,net in sims[0].items()}
    effective=min(n,p.get('layouts',p['ess']),p['ess'])
    summary=p['opponents'].summary()
    # The forgone card affects only the comparison, never a rollout.
    def score(card_option):
        hourly=None
        if rate is None:
            future=max((k for k in means if k!='now'),key=means.get)
            credit=0.
        else:
            # An opponent interrupting at this stage removes all time savings.
            # Use the very same Monte Carlo paths that determine who pays.
            reach3=~stop if r==2 else np.ones(n,dtype=bool)
            reach4=wait
            delay=rate.delays(r,reach3.astype(float),reach4.astype(float))
            hourly=choose(means,card_option,{k:float(np.mean(v)) for k,v in delay.items()},
                          rate.coins_per_second,cash>=rules.start+fee)
            future=hourly['alternative']
            credit=rate.coins_per_second*delay[future]
        paired=[data['now']-data[future]-card_option for data in sims]
        changes=[round(float(x.mean())) for x in paired]
        adjusted=paired[0]+credit
        noise=round(float(adjusted.std()/np.sqrt(effective)))
        take=hourly["choice"]=="now" if hourly else bool(cash>=rules.start+fee and adjusted.mean()>0)
        if hourly:
            adjusted_changes=[round(float((x+credit).mean())) for x in paired]
            hourly['scoreRange']=[min(adjusted_changes),max(adjusted_changes)]
        else:
            adjusted_changes=changes
        return dict(round=r,fee=fee,futureFee=rules.rush_third if r==2 else None,reach=prob[r-1],
            nextReach=prob[2],remielle=remielle,plans=scores,draws=n,delta=changes[0],cardOption=card_option,
            range=[min(changes),max(changes)],noise=noise,close=abs(adjusted_changes[0])<=noise,
            sensitive=min(adjusted_changes)<0<max(adjusted_changes),take=take,choice='now' if take else future,
            evidence=summary,**({'hourly':hourly} if hourly else {}),
            label='可考虑抢拍' if take else ('等第三轮再算' if future=='third' else '暂不抢拍'))
    if rescore is not None:
        rescore.append(score)
    return score(card_option)
