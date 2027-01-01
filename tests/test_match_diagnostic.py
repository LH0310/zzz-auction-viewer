"""Exercise active and legacy logs after setup_assets.py, without a game or network."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from match_diagnostic import export_match
from replay_diagnostic import load, request, solve, wait_span


class PortableLog(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log=Path(folder.name)/'20261220-181818-aa11bb22.jsonl'
        self.file=Path(folder.name)/'report.json'
        self.event('start',id=self.log.stem,date='PRIVATE',version='139.0')
        self.state=dict(venue='富豪场',round=1,hero=2,phase='buy',closed='',facts={'8201':25},
            tiles=[dict(x=0,y=0,w=3,h=3,q='B',itemId=87,name='PRIVATE')],
            observed=dict(offers=[dict(id=2001,source='buy',given=True,player='PRIVATE')],
                slow_frame_ms=dict(ocr=210,grid=24,read=355),
                sampling=dict(workers=4,peer='PRIVATE',costs=dict(inferMs=76.5,private='PRIVATE')),
                raw='PRIVATE',board_pending=True),issue='PRIVATE')
        self.event('frame',seq=1,t=356,ms=356,state=self.state,
            model=dict(title='PRIVATE',clueLog=[dict(id=2001,source='已购',round=1,label='PRIVATE')]))
        self.event('display',seq=1,action='shown',latency=390)
        self.event('frame',seq=2,t=580,ms=50)

    def event(self,event,**fields):
        with self.log.open('a',encoding='utf8') as out:
            out.write(json.dumps(dict(event=event,**fields))+'\n')

    def test_active_private_and_deltas(self):
        raw=export_match(self.log,True)
        self.assertNotIn(b'PRIVATE',raw)
        self.assertNotIn(self.log.stem.encode(),raw)
        self.file.write_bytes(raw)
        d=load(self.file)
        self.assertEqual(d['version'],'139.0')
        self.assertEqual(d['status'],'active')
        self.assertIsNone(d['build'])
        self.assertEqual(len(d['inputs']),1)
        self.assertEqual([r['ms'] for r in d['frames']],[356,50])
        self.assertEqual(wait_span(d['frames'])[0],224)
        self.assertEqual(d['frames'][0]['latency'],390)
        self.assertEqual(d['frames'][0]['sampling'],dict(workers=4,inferMs=76.5))
        self.assertEqual(d['inputs'][0]['receipts'][0]['id'],2001)
        self.assertIsNone(d['inputs'][0]['confirmed'])
        room,e=request(d['inputs'][0])
        self.assertEqual(room,'富豪场')
        self.assertEqual(dict(e.tiles[0])['itemId'],87)
        self.assertEqual(dict(e.facts),{8201:25})

    def test_partial_snapshot(self):
        with self.log.open('ab') as f:
            f.write(b'{"event":"frame","seq":')
        d=json.loads(export_match(self.log))
        self.assertEqual((d['status'],len(d['frames']),d['skipped']),('incomplete',2,1))

    def test_replay_and_bad_geometry(self):
        self.state.update(tiles=[],facts={},venue='大众场')
        self.state['observed']=dict(valuation_input=dict(closed='',confirmed=False,scene=''))
        self.event('frame',seq=3,t=680,ms=88,state=self.state)
        self.event('end',reason='settle')
        d=json.loads(export_match(self.log))
        self.assertEqual(d['status'],'ended')
        item=d['inputs'][-1]
        ms,q=solve(item)
        self.assertGreaterEqual(ms,0)
        self.assertEqual(len(q),4)
        for invalid in [dict(tiles=[dict(x=11,y=1,w=2,h=1)]),dict(tiles=[dict(x=1,y=0)]*2),
                        dict(tiles=None),dict(venue=None),dict(facts={'8201':999999})]:
            with self.assertRaises(ValueError):
                request(dict(item,**invalid))

    def test_invalid_file(self):
        self.file.write_bytes(b'{"format":"other"}')
        with self.assertRaises(ValueError):
            load(self.file)


if __name__=='__main__':
    unittest.main()


def test_hardware_privacy_and_replay(tmp_path,capsys):
    from replay_diagnostic import analyze
    path=tmp_path/'test.jsonl'
    rows=[dict(event='start'),dict(event='hardware',t=20,metrics=dict(cpu='Intel Core i5',gpu='PRIVATE',
          user='PRIVATE',appCpuPct=0,cpuPct=88,serial='PRIVATE')),
          dict(event='hardware',t=25,metrics=dict(runtime='numpy-cpu',liveFallback=True,cudaCalls=3,fallback='runtime')),
          dict(event='benchmark',metrics=dict(protocol='cpu-1',medianMs=120,samplesPerSec=100,effectivePerSec=5,path='PRIVATE')),
          dict(event='frame',seq=1,t=101,ms=100,model={},state=dict(phase='buy',observed=dict(
               sampling=dict(epoch=3,samplesPerSec=99,effectivePerSec=0,meanJobMs=51))))]
    path.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    raw=export_match(path)
    assert b'PRIVATE' not in raw
    analyze(json.loads(raw),summary=True)
    text=capsys.readouterr().out
    assert '运行中回退' in text and '88% / 0%' in text and 'cpu-1' in text and '有效样本净增/秒 0' in text


def test_hardware_rates_and_backend(monkeypatch):
    from collections import Counter
    from types import SimpleNamespace as NS
    from box_stream import rates
    from hardware import vision
    import benchmark
    d=NS(backend=NS(name='NVIDIA GeForce RTX 5070'),grid_cuda_calls=7,net=True,cuda_error=None)
    assert not vision(d,7)['cudaUsed']
    assert vision(d,4)['cudaCalls']==3
    d.backend=None
    d.cuda_error='cuInit 100'
    monkeypatch.delenv('AUCTION_GRID_RUNTIME',raising=False)
    assert vision(d)['fallback']=='no_device'
    monkeypatch.setenv('AUCTION_GRID_RUNTIME','cpu')
    assert vision(d)['fallback']=='forced_cpu'
    routes=NS(selected=1,pools={1:NS(empirical=False)})
    assert rates(Counter(candidates=20),Counter({('gain',1):5}),routes,2)==dict(samplesPerSec=10,effectivePerSec=2.5)
    assert rates(Counter(),Counter(),routes,1)=={}
    assert benchmark.run(NS(file=True))[1]==409


def test_compressed_diagnostic_round_trip():
    import journal
    case = PortableLog()
    case.setUp()
    try:
        case.event("end", reason="manual")
        report = export_match(case.log)
        replay = journal.replay(case.log, full=True)
        packed = journal.compress_closed(case.log)
        assert export_match(packed) == report
        assert journal.replay(packed, full=True) == replay
        assert journal.paths(packed.parent) == [packed]
    finally:
        case.doCleanups()
