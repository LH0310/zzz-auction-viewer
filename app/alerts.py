"""Decision sounds. No microphone, external files or volume changes."""
import io
import math
import queue
import struct
import threading
import time
import wave
from functools import lru_cache

LABELS={'buy':'选购','lot':'竞线索','rush':'抢拍'}
NOTES={'buy':((659,85),(988,120)), 'lot':((784,60),(988,60),(1175,90)),
       'rush':((523,75),(784,75),(1047,130))}

@lru_cache(None)
def wav(kind):
    rate=22050
    with io.BytesIO() as out:
        with wave.open(out,'wb') as file:
            file.setparams((1,2,rate,0,'NONE','not compressed'))
            for hz,ms in NOTES[kind]:
                length=ms*rate//1000
                values=[]
                for i in range(length):
                    phase=math.tau*hz*i/rate
                    level=8500*min(1,i/120,(length-i)/380)*math.exp(-1.1*i/length)
                    values.append(round(level*(math.sin(phase)+.14*math.sin(2*phase))))
                file.writeframes(struct.pack('<%dh'%length,*values)+bytes(2*(rate//40)))
        return out.getvalue()

def play_native(data):
    import winsound
    winsound.PlaySound(data,winsound.SND_MEMORY|winsound.SND_NODEFAULT)

class Player:
    # SND_MEMORY needs synchronous playback. Keep just the newest request
    # and play on a dedicated daemon, never on the capture or Tk thread.
    def __init__(self,backend=play_native):
        self.backend=backend
        self.queue=queue.Queue(1)
        self.error=None
        threading.Thread(target=self.run,daemon=True,name='decision-sound').start()
    def cancel(self):
        try:self.queue.get_nowait()
        except queue.Empty:pass
    def put(self,kind):
        self.cancel()
        self.queue.put_nowait((kind,time.monotonic()))
    def run(self):
        while True:
            kind,stamp=self.queue.get()
            if kind is None:return
            if time.monotonic()-stamp>.45:continue
            try:
                self.backend(wav(kind))
                self.error=None
            except Exception as exc:
                self.error=type(exc).__name__

class Tracker:
    def __init__(self):
        self.match=None;self.sent=set();self.last_price=-1.
    def observe(self,x,now,enabled):
        match=x.get('match')
        if not enabled or not match or x.get('partial') or x.get('leading'):
            return
        if match!=self.match:
            self.match=match;self.sent.clear();self.last_price=-1.
        r=x.get('round');phase=x.get('phase')
        if x.get('mode')!='go':return
        if (x.get('rush') or {}).get('take'):
            key=('rush',r)
        elif phase=='buy' and x.get('buyOptions'):
            valid={c.get('slot') for c in x.get('cards',()) if c.get('fee') and (c.get('gain') or 0)>0}
            slots=set(x['buyOptions'])
            if len(slots)!=2 or not slots<=valid or x.get('readOnly'):return
            key=('buy',r,bool(x.get('secondPurchase')))
        elif phase in ('buy','lot'):
            slot=x.get('slot')
            card=next((c for c in x.get('cards',[]) if c.get('slot')==slot),None)
            if not slot or not card or not card.get('fee') or (card.get('gain') or 0)<=0:return
            key=('buy',r,bool(x.get('secondPurchase'))) if phase=='buy' else ('lot',r,slot)
        else:return
        if key in self.sent:return
        # If prices race ahead, the next fresh frame can still notify for
        # the latest decision. Never queue a chain of superseded prices.
        if key[0]=='lot':
            if now-self.last_price<.45:return
            self.last_price=now
        self.sent.add(key)
        return key[0]

