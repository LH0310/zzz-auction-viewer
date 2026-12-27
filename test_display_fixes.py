"""Do not cash an animated subtotal, even when it survives repeated OCR."""
from unittest.mock import patch
from reader import Reader,np
from settlement import payouts_pending,checked,FinalValue

def test_pending_payouts():
    im=np.full((480,852,3),40,dtype=np.uint8)
    assert not payouts_pending(im)
    for x,col in zip((218,278,338),((0,58,252),(253,0,223),(255,140,0))):
        im[326:333,x-15:x+15]=col
    assert payouts_pending(im)
    final=im.copy()
    final[340:347,203:229]=215 # Neutral or zero digits must still count.
    assert not payouts_pending(final)
    r=Reader()
    r.stage=lambda im:'settle'
    def read(im):
        r.audit.update(receipt_numbers=digits,confidence=[.95]*3)
        rec=dict(zip(('value','cost','winnerNet'),digits),won=won)
        return rec if checked(rec) else None
    r.settlement=read
    with patch('reader.time.monotonic') as t:
        for won,net in [(False,-379450),(True,0),(True,355000),(False,0)]:
            r.reset();r.room=r.started=True
            digits=[1773000,3739000,-1966000]
            for now in (1.,1.1,1.4,1.8,2.2,4.0,24.,62.):
                t.return_value=now
                assert not r.read(im).get('settlementEnded')
                assert r.audit['payouts_pending'] and not r.receipt_tracker.label()
            digits=[3739000+net,3739000,net]
            for now in (62.1,62.2,62.4):
                t.return_value=now
                assert not r.read(final).get('settlementEnded')
            t.return_value=62.9
            assert r.read(final)['receipt']==dict(value=digits[0],cost=3739000,winnerNet=net,won=won)
        for empty in (True,False):
            r.reset();r.room=r.started=True
            digits=[None,None,None] if empty else [1773000,3739000,-1966000]
            t.return_value=0.
            assert not r.read(im).get('settlementEnded')
            t.return_value=8 if empty else 81
            result=r.read(im)
            assert result['settlementEnded'] and not result['receipt'] and not result['valueOnly']
    # The same pending frames passed through journal.replay must not give a label.
    tracker=FinalValue()
    for now in range(30):
        tracker.feed(100*now,dict(receipt_numbers=digits,confidence=[.96]*3,payouts_pending=True))
    assert not tracker.label()
    print('PASS subtotal held, won/lost/zero and no receipt, replay, timeout')

if __name__=='__main__':test_pending_payouts()

def test_local_rush():
    from game_rules import WEALTHY
    r = Reader()
    r.room, r.rules = True, WEALTHY
    r.manual, r.hero, r.lastRound, r.phase = .8, 11, 2, "buy"
    im = np.zeros((480, 852, 3), np.uint8)
    im[69:71,82:89] = im[73:78,83:92] = im[79:81,81:93] = (18,180,240)

    def observe(rd, spent, image=im):
        r.audit = dict(spent=spent)
        r.observe_rush(image, rd)

    # A local portrait alone and a large expense alone are insufficient.
    for rd, spent in ((1,310000), (2,None), (2,10000)):
        observe(rd, spent)
        observe(rd, spent)
        assert not r.rush_vote and not r.rush_round
    observe(2, 310000)
    assert r.rush_vote == (2,1) and not r.rush_round
    observe(2, 310000, im*0)
    assert not r.rush_vote
    observe(2, 310000)
    assert r.reach == (1.,.8,.8)
    observe(2, 310000)
    assert r.rush_round == 2 and r.audit["ownRush"] and "confirmedRush" not in r.audit
    assert not r.rush_confirmed and not r.initiator
    assert r.reach == (1.,0.,0.)
    assert r.transitions["finalRound"] == 2 and r.transitions["ownRush"]
    assert "confirmedRush" not in r.transitions
    m = dict(round=2)
    r.rush_status(im,m)
    assert m["ownRush"] and "confirmedRush" not in m and "rush" not in m
    assert "本方" in m["rushWait"]
    observe(2,None,im*0)
    r.options("auto","95")
    assert r.reach == (1.,0.,0.)
    observe(3, 210000)
    assert not r.rush_round and r.reach == (1.,.95,.95)
    observe(3, 210000)
    assert r.rush_round == 3 and r.reach == (1.,.95,0.)
    r.reset()
    assert not r.rush_round and not r.rush_vote and "ownRush" not in r.transitions
