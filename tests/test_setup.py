"""Regression checks without game data, network or Windows."""

import sys
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT)]
import local_data
import setup_assets as setup


class Setup(unittest.TestCase):
    def test_rules(self):
        cards, labels = local_data.clues()
        self.assertEqual(len(cards), 121)
        self.assertEqual({str(c["id"]) for c in cards}, set(labels))
        self.assertEqual(next(c["args"] for c in cards if c["id"] == 8519), [5, 5, 6])

    def test_reject_bad_catalogue(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "wrong.json"
            p.write_text(json.dumps({"items": [["B", "x", 1, 1, 0]]}))
            with self.assertRaises(ValueError):
                local_data.build(p, Path(tmp))
            self.assertFalse((p.parent / "app").exists())

    def test_verified_members_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pack = base / "input.zip"
            files = {"app/data.json": setup.digest(b"example")}
            with zipfile.ZipFile(pack, "w") as z:
                z.writestr("app/data.json", b"example")
                z.writestr("../unexpected.py", b"bad")
                z.writestr("app/desktop.py", b"bad")
            with patch.object(setup, "FULL", files):
                setup.copy_pack(pack, base / "out")
                self.assertFalse((base / "unexpected.py").exists())
                self.assertFalse((base / "out/app/desktop.py").exists())
                self.assertTrue(setup.valid(base / "out", files))
                files["app/data.json"] = setup.digest(b"corrupted")
                with self.assertRaises(ValueError):
                    setup.copy_pack(pack, base / "rejected")

    def test_phases(self):
        import numpy as np
        from reader import Reader
        from scan import ref
        r=Reader()
        for sec,phase in [(118,'buy'),(142,'pub'),(164,'lot'),(240,'bid'),(274,'settle'),(630,'settle')]:
            self.assertEqual(r.stage(ref(sec)),phase)
        self.assertEqual(r.stage(np.zeros_like(ref(118))),'idle')

    def test_expense(self):
        import numpy as np
        from recognition.livebid import ZERO
        from recognition.screen import read_expense
        im=np.zeros((480,852,3),np.uint8)
        def fee(word=('本局投入0',.88),paid=False):
            return read_expense(im,word,paid_seen=paid,phase='buy',user_zero=False,read=None,audit={})
        self.assertIsNone(fee(('0',.99)))
        for x,y in [(644,67),(650,72),(657,77)]:
            im.fill(0)
            im[y:y+21,x:x+67]=ZERO
            self.assertEqual(fee(),0)
            self.assertIsNone(fee(paid=True))
            self.assertEqual(fee(('本局投入 6,000',.93)),6000)
            im[y+6:y+14,x+45:x+49]=245
            self.assertIsNone(fee())

    def test_grid_fallback(self):
        import numpy as np
        from recognition.legacy import board
        from contour_v2 import decoder
        with patch.object(decoder, "read", return_value=None):
            result=board([np.zeros((480,852,3),np.uint8)])
            self.assertEqual(result.engine,"legacy-v28")

    def test_default_pack(self):
        setup.verify_models()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            local_data.build(None, root)
            app = root / "app"
            self.assertEqual(
                {f.relative_to(root).as_posix() for f in app.rglob("*") if f.is_file()},
                setup.LOCAL,
            )
            self.assertEqual(setup.digest((app/"names.json").read_bytes()), setup.TRAINED["trained/names.json"])
            for model in ("names.json","models/items23.npz","models/fingerprints.npz",
                          "models/s_catalog.npz","models/z_catalog.npz","models/z_poses.npz"):
                self.assertEqual(setup.TRAINED["trained/"+Path(model).name], setup.FULL["app/"+model])
            seed = json.loads((app / "initial_stock.json").read_bytes())
            self.assertEqual(seed["games"], [])
            self.assertEqual(
                [len(seed["profiles"][room]) for room in local_data.ROOMS],
                [31, 50, 392],
            )
            for n in setup.BUNDLED:
                self.assertEqual(setup.digest((root / n).read_bytes()), setup.FULL[n])
            self.assertEqual(len(json.loads((app / "names.json").read_bytes())), 355)
