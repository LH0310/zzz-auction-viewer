import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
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
        files = [self.add(i, managed=True) for i in range(2, 505)]
        summary = self.root / "rounds" / (files[0].stem + ".json")
        summary.parent.mkdir()
        summary.write_text("{}")
        journal.trim_history(self.root, files[-1].stem)
        self.assertEqual(journal.paths(self.root), files[:-501:-1] + [bad, old])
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
            self.assertEqual(path.suffix, ".zst")
            self.assertTrue(next(journal.records(path))["managed"])
            self.assertEqual(journal.replay(path)["end"], "manual")

    def test_mixed_storage_and_byte_limit(self):
        raw = self.add(1, managed=True)
        packed = journal.compress_closed(self.add(2, managed=True))
        latest = journal.compress_closed(self.add(3, managed=True))
        budget = packed.stat().st_size + latest.stat().st_size
        journal.trim_history(self.root, latest.stem, budget=budget)
        self.assertFalse(raw.exists())
        self.assertEqual(journal.paths(self.root), [latest, packed])
        journal.trim_history(self.root, latest.stem, budget=budget-1)
        self.assertEqual(journal.paths(self.root), [latest])
        journal.trim_history(self.root, latest.stem, budget=1)
        self.assertEqual(journal.paths(self.root), [])

    def test_corrupt_archive_and_verification_failure(self):
        raw = self.add(1, managed=True)
        original = raw.read_bytes()
        with patch("log_storage.hashlib.file_digest", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                journal.compress_closed(raw)
        self.assertEqual(list(self.root.iterdir()), [raw])
        self.assertEqual(raw.read_bytes(), original)
        packed = journal.compress_closed(raw)
        packed.write_bytes(packed.read_bytes()[:10])
        with self.assertRaises(ValueError):
            list(journal.records(packed))

    def test_background_finish_and_fallback(self):
        with patch.object(journal, "ROOT", self.root), patch.dict("os.environ", AUCTION_HARDWARE="0"):
            for fail in [True, False]:
                log = journal.Journal()
                log.begin()
                path = self.root / (log.id + ".jsonl")
                self.assertTrue(path.exists())
                with patch.object(journal, "compress_closed", wraps=journal.compress_closed,
                                  side_effect=OSError("full") if fail else None):
                    log.defer_finish("manual")
                    log.writer.shutdown()
                    log.pending[0].result()
                self.assertEqual(path.exists(), fail)
                self.assertEqual(journal.replay(path)["end"], "manual")
                self.assertEqual(journal.locate(self.root, log.id).suffix, ".jsonl" if fail else ".zst")
