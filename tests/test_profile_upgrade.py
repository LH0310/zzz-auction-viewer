import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import journal
import profile_upgrade as upgrade


class Upgrade(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.old = Path(temp.name) / "旧目录"
        self.new = Path(temp.name) / "新 目录"
        self.logs = self.old / "logs"
        (self.logs / "rounds").mkdir(parents=True)
        (self.old / "native").mkdir()

    def game(self, n, finished=True):
        key = f"20261223-120000-{n:08x}"
        path = self.logs / (key + ".jsonl")
        rows = [dict(event="start", schema=1, id=key, date="today")]
        if finished:
            rows.append(dict(event="end", reason="manual"))
        path.write_text("".join(json.dumps(x)+"\n" for x in rows))
        return path

    def test_idle_conversion_and_retry(self):
        old = self.game(1)
        active = self.game(2, False)
        invalid = self.game(3)
        invalid.write_bytes(b"broken")
        stop = threading.Event()
        with patch.object(upgrade, "compress_closed", side_effect=OSError("full")):
            upgrade.pack_history(self.logs, stop, lambda: False, 2**63)
        self.assertTrue(old.exists())
        upgrade.pack_history(self.logs, stop, lambda: False, 2**63)
        self.assertTrue(active.exists() and invalid.exists())
        self.assertFalse(old.exists())
        self.assertEqual(journal.replay(old.with_suffix(".zst"))["end"], "manual")

    def test_copy_both_formats_only_portable_data(self):
        old = self.game(1)
        packed = journal.compress_closed(self.game(2))
        active = self.game(3, False)
        summary = self.logs / "rounds" / (old.stem + ".json")
        summary.write_bytes(b'{"stock":1}')
        for name in ("preferences.json","sampling.json","status.json","record-failures.flag"):
            (self.old/"native"/name).write_bytes(b"{}")
        (self.new/"native").mkdir(parents=True)
        prefs = self.new/"native/preferences.json"
        prefs.write_bytes(b'{"sound":false}')
        upgrade.migrate(self.old, self.new)
        self.assertEqual(prefs.read_bytes(), b'{"sound":false}')
        self.assertEqual((self.new/"native/sampling.json").read_bytes(), b"{}")
        self.assertFalse((self.new/"native/status.json").exists())
        self.assertFalse((self.new/"native/record-failures.flag").exists())
        self.assertEqual((self.new/"logs/rounds"/summary.name).read_bytes(), summary.read_bytes())
        self.assertTrue(old.exists() and packed.exists() and active.exists())
        files = journal.paths(self.new/"logs")
        self.assertEqual([p.stem for p in files], [packed.stem, old.stem])
        self.assertTrue(all(p.suffix == ".zst" and upgrade.complete(p) for p in files))
        files[0].unlink()
        upgrade.migrate(self.old, self.new, once=True)
        self.assertFalse(files[0].exists())

    def test_cancel_and_race_with_current_game(self):
        file = self.game(1)
        stop = threading.Event()
        upgrade.pack_history(self.logs, stop, lambda: False, 0)
        self.assertTrue(file.exists())
        stop.set()
        upgrade.pack_history(self.logs, stop, lambda: True)
        self.assertTrue(file.exists())

    def test_failed_copy_can_resume(self):
        path = self.old / "native/preferences.json"
        path.write_bytes(b"{}")
        with patch("profile_upgrade.publish_new", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                upgrade.migrate(self.old, self.new)
        self.assertFalse((self.new / ".profile-import-v1").exists())
        self.assertFalse(list((self.new/"native").iterdir()))
        upgrade.migrate(self.old, self.new, once=True)
        self.assertEqual(path.read_bytes(), (self.new/"native/preferences.json").read_bytes())
