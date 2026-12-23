"""Re-read local incident pixels with the installed recognizer, without a live journal."""

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2 as cv
import numpy as np
from game_rules import VENUES
from viewer_version import identity

from recognition.failure_frames import fields, normalized


def image(path):
    data = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)
    if data is None:
        raise ValueError("无效的 PNG")
    return data


def replay(event, *, original=False):
    from reader import Reader

    path = Path(event)
    meta = json.loads(path.read_bytes())
    if meta["schema"] != 1 or path.name != "event.json":
        raise ValueError("回放格式不支持")
    reader = Reader()
    reader.started = True
    records = []
    first = meta["frames"][0]["context"]
    # No prior recommendations, card values, recognized tiles or settlement.
    # Only restore the mode and roles known BEFORE the first sampled image.
    reader.options(first["role"], first["reach"])
    if first.get("venue") in VENUES:
        price = VENUES[first["venue"]].buy_price
        for _ in range(2):
            reader.check_venue("buy", price)
    reader.lastRound = first.get("round") or 0
    reader.hero = first.get("hero")
    match = None
    for frame in meta["frames"]:
        seq = int(frame["seq"])
        im = image(path.parent / f"{seq:07d}.png")
        if im.shape != (480, 852, 3):
            raise ValueError("识别输入尺寸异常")
        if seq == meta["seq"] and original and meta.get("original") is not None:
            client = image(path.parent / "original.png")
            if list(client.shape[:2]) != meta["original"]:
                raise ValueError("原图尺寸异常")
            rebuilt = normalized(client)
            match = bool(np.array_equal(im, rebuilt))
            im = rebuilt
        try:
            view = reader.read(im)
            current = fields(reader)
            current.update(phase=reader.phase, mode=view.get("mode"))
        except Exception as exc:  # noqa: BLE001 - isolate each incident
            current = {"error": type(exc).__name__}
        records.append(dict(seq=seq, **current))
    return {
        "game": meta["game"],
        "seq": meta["seq"],
        "reasons": meta["reasons"],
        "recordedBuild": meta["build"],
        "replayed": identity(),
        "inputMatches": match,
        "originalMissing": meta.get("original") is None,
        "recorded": meta["observed"],
        "reads": records,
    }


def check_incidents(folder):
    """Only reviewed trigger-frame fields are labels. Archived OCR may be wrong."""

    manifest = folder / "expected.json"
    if not folder.exists():
        print("SKIP incident labels", manifest)
        return
    cases = json.loads(manifest.read_bytes())
    if not isinstance(cases, dict) or not cases:
        raise ValueError("Expected a nonempty incident mapping")
    for name, expected in cases.items():
        event = (folder / name / "event.json").resolve()
        if not event.is_relative_to(folder.resolve()) or not isinstance(expected, dict) or not expected:
            raise ValueError(f"Invalid incident label: {name}")
        result = replay(event, original=True)
        if result["inputMatches"] is False or any("error" in r for r in result["reads"]):
            raise AssertionError(f"{name}: invalid pixels or reader error")
        trigger, = [r for r in result["reads"] if r["seq"] == result["seq"]]
        actual = json.loads(json.dumps(trigger))
        for key, value in expected.items():
            if key == "seq" or key not in actual or actual[key] != value:
                raise AssertionError(f"{name}: {key} expected {value!r}, got {actual.get(key)!r}")
    print("Reviewed incidents passed:", len(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="event.json 或存档文件夹")
    parser.add_argument(
        "--original", action="store_true", help="用窗口原图重新缩放，校验识别输入"
    )
    parser.add_argument("--seq", type=int)
    args = parser.parse_args()
    events = (
        [args.path] if args.path.is_file() else sorted(args.path.rglob("event.json"))
    )
    total = errors = 0
    for event in events:
        if args.seq is not None and event.parent.name != f"{args.seq:07d}":
            continue
        total += 1
        try:
            result = replay(event, original=args.original)
            if result["inputMatches"] is False or any(
                "error" in r for r in result["reads"]
            ):
                errors += 1
        except (OSError, ValueError, IndexError, KeyError, TypeError, cv.error) as exc:
            errors += 1
            result = {"event": str(event), "error": type(exc).__name__}
        print(json.dumps(result, ensure_ascii=False, default=str), flush=True)
    if not total:
        parser.error("未找到对应的失败画面")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
