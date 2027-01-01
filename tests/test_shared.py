from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class SharedCore(unittest.TestCase):
    def test_snapshot_rejects_changes(self):
        shared = runpy.run_path(str(ROOT / "packaging/shared_core.py"))
        paths = [p.relative_to(ROOT).as_posix() for d in shared["GROUPS"]
                 for p in (ROOT/d).rglob("*") if p.is_file()]
        def read(name):
            return (ROOT/name).read_bytes()
        verify = shared["verify"]
        verify(read, paths)
        for key in ("tests/test_adaptive.py","app/reader.py","app/box_stream.py","trained/weight.ptx","trained/auction_cpu.dll"):
            with self.assertRaises(ValueError):
                verify(lambda n:b"changed" if n==key else read(n),paths)
        with self.assertRaises(ValueError):
            verify(read,paths+["app/valuation/extra.py"])

    def test_sampling_and_manual_pages(self):
        from hud import paint
        prefs=dict(alpha=90,role="auto",reach="auto",sampling="custom",
                   hardware=dict(limit=3,maximum=8,current=2,gpu="cuda"))
        for scale in (.8,1,1.5):
            def commands(manual):
                _,buttons=paint({},scale,expanded=True,settings=(prefs,True,None,None,manual))
                return {b[-1] for b in buttons}
            self.assertTrue({"manual_options","diagnose",("choose","maximum",4),
                             ("choose","sampling","balanced")} <= commands(False))
            self.assertTrue({"sampling_options",("choose","role","auto"),
                             ("choose","opponent",True)} <= commands(True))

    def test_acceleration_export(self):
        from match_diagnostic import clean_frame
        audit=dict(sampling=dict(weightGpu="ready",costs=dict(gpuWeightCalls=0,nativeBatches=5)))
        stats=clean_frame(dict(seq=1),dict(observed=audit),{},0)["sampling"]
        self.assertEqual(stats,dict(weightGpu="ready",gpuWeightCalls=0,nativeBatches=5))
        audit["sampling"]["weightGpu"]="private"
        self.assertNotIn("weightGpu",clean_frame(dict(seq=1),dict(observed=audit),{},0)["sampling"])

    def test_worker_counters(self):
        import box_stream
        from valuation import accelerator, placement
        def sample(*args, **kwargs):
            accelerator.gpu_calls+=2
            placement.native_batches+=1
        with patch.object(box_stream,"sample",sample), patch.object(accelerator,"gpu_calls",10), patch.object(placement,"native_batches",4):
            _,timing=box_stream.timed_sample(None,1,1)
            self.assertEqual((timing["gpuWeightCalls"],timing["nativeBatches"]),(2,1))


class ModelBinding(unittest.TestCase):
    def test_model_scope(self):
        from game_rules import PUBLIC, NEWCOMER_RULES, WEALTHY
        from infer import Bank
        from journal import Journal
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        with TemporaryDirectory() as folder:
            j = Journal(folder)
            r = SimpleNamespace()
            for rules, date, expected in [
                (WEALTHY, "20261221", False),
                (WEALTHY, "20261222", True),
                (NEWCOMER_RULES, "20261222", True),
                (PUBLIC, "20261222", False),
            ]:
                j.id = date + "-020000-abcdef00"
                r.bank = Bank(room=rules.name)
                j.bind(r, rules)
                self.assertEqual(hasattr(r.bank, "pressure"), expected)
                self.assertEqual(r.position_model is not None, rules == NEWCOMER_RULES and expected)
                if r.position_model is not None:
                    self.assertEqual(r.position_model.room, rules.name)
                if expected:
                    self.assertEqual(r.bank.pressure["room"], rules.name)

    def test_explicit_category_diagnostic(self):
        from game_rules import WEALTHY
        from match_diagnostic import scenario
        from replay_diagnostic import request
        s = dict(hero=1, venue=WEALTHY.name, closed="", facts={},
                 tiles=[dict(x=1,y=0,w=2,h=1,c="珠宝饰品")],
                 observed=dict(skill_categories=["珠宝饰品"],complete_reveals=[7001]))
        _,e = request(scenario(s,{}))
        self.assertEqual(e.reveal.explicit, ("珠宝饰品",))
