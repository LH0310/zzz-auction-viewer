"""Local smoke tests using only packaged templates. Never connects to the game."""

import os
import sys
import tempfile
from pathlib import Path


def check():
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "app"))
    import details
    import journal
    import numpy as np
    import reader
    from decision.bid_ev import auction
    from decision.final import break_even, ceiling
    from decision.opponents import Ledger as Opponents
    from game_rules import VENUES
    from item_prior import Ledger
    from manifest import refs
    from recognition.legacy import board, faces
    from scan import ref

    with tempfile.TemporaryDirectory() as tmp:
        log = journal.Journal(tmp)
        log.begin()
        assert not log.failed and log.settlement_image is None
        log.finish("manual")
        packed = journal.compress_closed(journal.paths(tmp)[0])
        assert journal.replay(packed)["end"] == "manual"
        print("Zstd journal round-trip OK")
    from contour_v2 import decoder
    from shadow_net import weights

    assert decoder.net is not None and weights()["price"].size == 356
    r = reader.Reader()
    assert r.stage(np.zeros((480, 852, 3), dtype=np.uint8)) == "idle"
    from profile_mode import ART, LOCAL, CUSTOM_ICONS

    assert len(faces(np.zeros((480, 852, 3), dtype=np.uint8))) == 4
    if LOCAL:
        print("Trained models: OCR, grid, category and portrait.")
        from item_fingerprint import atlas, catalog_bank, pose_bank
        if not ART:
            raise ValueError("缺少藏品识别模型，请重新安装")
        def check_vectors(count, first, second):
            for vectors, width in ((first, 192), (second, 384)):
                if vectors.shape != (count, width) or not np.isfinite(vectors).all():
                    raise ValueError("藏品识别特征无效")
        check_vectors(355, atlas(), refs())
        for grade in ("S", "Z"):
            ids, first, second = catalog_bank(grade)
            check_vectors(len(ids), first, second)
        if not CUSTOM_ICONS:
            ids, first, second = pose_bank()
            check_vectors(len(ids), first, second)
        print("Item matching OK: 355 catalogue entries")
        board([np.zeros((480, 852, 3), dtype=np.uint8)])
        assert (
            len(r.ocr(np.zeros((480, 852, 3), dtype=np.uint8), [(465, 16, 516, 34)]))
            == 1
        )
    test_templates(r, ref, board, refs)
    assert len(details.page()) > 1000
    print("Reader and panel OK")
    from repeat_box import load
    if len(load("99991231-235959").boxes) != 4764:
        raise ValueError("Historical box catalogue failed verification")
    print("Historical boxes OK: 4764")
    for room, rules in VENUES.items():
        b = reader.Bank(room=room)
        prior = Ledger().before("99999999-000000", room)
        prior.apply(b)
        p = reader.Evidence.capture("", [], {}, (0, 0.0)).estimate(
            b, (), Opponents(rules).before("")
        )
        assert np.isclose(p["w"].sum(), 1)
        bid = ceiling(float(p["v"] @ p["w"]), rules)
        assert bid and rules.legal_price(bid) and 0 <= break_even(p, bid, 0, rules) <= 1
        policy = auction(
            p, 0, min(rules.max_bid, rules.start + 20 * rules.increment), 3
        )["policy"]
        assert policy and all(
            not d["bid"] or rules.legal_price(d["bid"]) for d in policy.values()
        )
        print("Venue OK", rules.increment, bid, len(policy))
    if os.name == "nt":
        import tkinter as tk

        import desktop

        root = tk.Tk()
        root.withdraw()
        strip = desktop.Strip(root, lambda *args: None)
        strip.compact("Self-test", False)
        assert strip.photo is not None
        assert any(cmd=="logs" for *_,cmd in strip.buttons)
        assert b'/diagnostic' in details.page()
        root.destroy()
        print("Native overlay render OK")


def test_templates(r, ref, board, refs):
    for sec, phase in zip(
        [118, 142, 164, 240, 274, 630], ["buy", "pub", "lot", "bid", "settle", "settle"]
    ):
        assert r.stage(ref(sec)) == phase
    from recognition.livebid import ZERO, zero_fee
    sample=ref(118).copy()
    sample[72:93,650:717]=ZERO
    assert zero_fee(sample)[0]
    board([ref(118)])
    assert len(refs()) == 355
    assert len(r.ocr(ref(118), [(465, 16, 516, 34)])) == 1
    print("Templates and catalogue OK")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from setup_assets import mode

    try:
        print("Resources:", mode())
    except ValueError:
        raise SystemExit("Missing or changed files. Run Install.cmd.")
    if len(sys.argv) == 3 and sys.argv[1] in ("--migrate", "--upgrade-default"):
        sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
        from profile_mode import PROFILE, STORAGE
        from profile_upgrade import migrate
        previous = Path(sys.argv[2])
        if not previous.is_dir():
            raise SystemExit("找不到原数据盘，请连接后重试。")
        migrate(previous / STORAGE, PROFILE, once=sys.argv[1] == "--upgrade-default")
    elif "--assets" not in sys.argv:
        check()
