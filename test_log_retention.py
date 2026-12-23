import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "app"))
import journal


class Retention(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def add(self, n, **kw):
        game = f"20261223-120000-{n:08x}"
        path = self.root / (game + ".jsonl")
        path.write_text(json.dumps(dict(event="start", id=game, **kw)) + "\n")
        return path

    def test_limit_preserves_legacy_unknown_and_summaries(self):
        old = self.add(0)
        bad = self.add(1)
        bad.write_bytes(b"broken")
        files = [self.add(i, managed=True) for i in range(2, 55)]
        summary = self.root / "rounds" / (files[0].stem + ".json")
        summary.parent.mkdir()
        summary.write_text("{}")
        journal.trim_history(self.root, files[-1].stem)
        self.assertEqual(journal.paths(self.root), files[:-51:-1] + [bad, old])
        self.assertTrue(summary.exists())

    def test_budget_and_active(self):
        a,b,c,d = [self.add(i, managed=True) for i in range(4)]
        journal.trim_history(self.root, c.stem, budget=1)
        self.assertEqual(journal.paths(self.root), [d,c])

    def test_real_finish(self):
        with patch.object(journal, "ROOT", self.root), patch.dict("os.environ", AUCTION_HARDWARE="0"):
            log = journal.Journal()
            log.begin()
            log.finish("manual")
            path, = journal.paths()
            self.assertTrue(next(journal.records(path))["managed"])
            self.assertEqual(journal.replay(path)["end"], "manual")
