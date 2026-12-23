"""Upgrade one profile. Only portable settings, learning data and finished games."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from log_storage import compress_closed, open_log, publish_new
from zstandard import ZstdError


def linked(path):
    return path.is_symlink() or os.path.isjunction(path)


def complete(path):
    """Check both ends without loading or parsing every frame of an old game."""
    try:
        with open_log(path) as (f, size):
            start = json.loads(f.readline(4096))
            if (not isinstance(start, dict) or start.get("event") != "start"
                    or start.get("schema") != 1 or start.get("id") != path.stem):
                return False
            if path.suffix == ".jsonl":
                f.seek(max(0, size - 65536))
                tail = f.read()
            else:
                tail = b""
                total = f.tell()
                while chunk := f.read(131072):
                    total += len(chunk)
                    tail = (tail + chunk)[-65536:]
                if total != size:
                    return False
            end = json.loads(tail.rstrip().rsplit(b"\n", 1)[-1])
            return isinstance(end, dict) and end.get("event") == "end"
    except (ValueError, RecursionError):
        return False


def pack_history(folder, stop, busy, cutoff=None):
    """Only process files from before this viewer started. Resume on next launch."""
    import journal
    if cutoff is None:
        cutoff = time.time_ns()
    if linked(folder):
        return
    try:
        files = journal.paths(folder)
    except OSError:
        return
    for path in files:
        if path.suffix != ".jsonl":
            continue
        while busy() and not stop.is_set():
            stop.wait(1)
        if stop.is_set():
            return
        try:
            if path.stat().st_mtime_ns < cutoff and complete(path):
                compress_closed(path)
        except (OSError, ValueError, ZstdError):
            # The source remains available. A later launch can retry.
            continue
    if files and not stop.is_set():
        try:
            journal.trim_history(folder, files[0].stem)
        except OSError:
            pass


def copy_verified(src, dest):
    output = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
    tmp = Path(output.name)
    try:
        digest = hashlib.sha256()
        with output, src.open("rb") as f:
            while chunk := f.read(131072):
                digest.update(chunk)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").digest() != digest.digest():
                raise OSError("资料复制校验失败")
        publish_new(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def migrate(source, target, *, once=False):
    """Merge missing files before switching the launcher's remembered location."""
    marker = target / ".profile-import-v1"
    if source.resolve() == target.resolve() or (once and marker.is_file()):
        return
    if linked(source) or linked(target):
        raise OSError("不能通过链接迁移用户资料")
    import journal
    target.mkdir(parents=True, exist_ok=True)
    copied = skipped = 0
    print("正在检查旧版设置、学习数据和已结束的对局…", flush=True)
    for subdir, names in [
        ("native", ("preferences.json", "sampling.json")),
        ("logs", ("wealthy-ranks-v105.json",)),
        ("logs/rounds", None),
        ("logs/bid-history-v1", None),
    ]:
        src, dst = source / subdir, target / subdir
        if any(linked(p) for p in (source / "logs", target / "logs", src, dst)):
            raise OSError("不能通过链接迁移用户资料")
        if not src.is_dir():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        if names is None:
            names = [p.name for p in src.glob("*.json") if journal.NAME.fullmatch(p.stem)]
        files = [src / name for name in names]
        if subdir == "logs":
            files.extend(journal.paths(src))
        for path in files:
            if not path.is_file() or linked(path):
                continue
            dest = dst / path.name
            game = path.suffix in (".jsonl", ".zst")
            if os.path.lexists(dest) or (game and any(
                    os.path.lexists(dest.with_suffix(ext)) for ext in (".jsonl", ".zst"))):
                skipped += 1
                continue
            if game and not complete(path):
                skipped += 1
                continue
            if path.suffix == ".jsonl":
                compress_closed(path, copy_to=dst)
            else:
                copy_verified(path, dest)
            copied += 1
    if not marker.exists():
        marker.touch(exist_ok=False)
    print(f"已迁移 {copied} 个文件，跳过已有或未完成的记录 {skipped} 个。原目录已保留。")
