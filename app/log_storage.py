"""Streaming storage for completed matches. The game id is always Path.stem."""
from contextlib import contextmanager
import hashlib
import io
import os
from pathlib import Path
import tempfile

import zstandard as zstd


def locate(folder, game):
    plain = Path(folder) / (game + ".jsonl")
    packed = plain.with_suffix(".zst")
    return plain if plain.is_file() else packed


@contextmanager
def open_log(path):
    """Return a binary stream and its uncompressed size at open time."""
    try:
        raw = path.open("rb")
    except FileNotFoundError:
        # A history click can coincide with the settlement worker's rename.
        if path.suffix != ".jsonl":
            raise
        path = path.with_suffix(".zst")
        if path.is_symlink():
            raise ValueError("invalid archive")
        raw = path.open("rb")
    with raw:
        if path.suffix != ".zst":
            yield raw, os.fstat(raw.fileno()).st_size
            return
        try:
            size = zstd.frame_content_size(raw.read(18))
            if size < 0:
                raise ValueError("missing journal size")
            raw.seek(0)
            decoder = zstd.ZstdDecompressor(max_window_size=8 * 1024 * 1024)
            with io.BufferedReader(decoder.stream_reader(raw)) as stream:
                yield stream, size
        except zstd.ZstdError as exc:
            raise ValueError("invalid compressed journal") from exc


def publish_new(tmp, target):
    """Publish a verified file without replacing an existing destination."""
    if os.name == "nt":
        tmp.rename(target)  # Windows rename fails when the destination exists.
    else:
        os.link(tmp, target)


def compress_closed(path, *, copy_to=None):
    """Call only after the writer closes. Verify the complete frame before publication."""
    target = path.with_suffix(".zst")
    if copy_to is not None:
        target = copy_to / target.name
    if path.suffix != ".jsonl" or path.is_symlink() or os.path.lexists(target):
        raise ValueError("unexpected journal path")
    compressor = zstd.ZstdCompressor(level=1, write_checksum=True)
    output = tempfile.NamedTemporaryFile(dir=target.parent, suffix=".zst", prefix=".packing-",
                                         delete=False)
    tmp = Path(output.name)
    try:
        with output, path.open("rb") as source:
            size = os.fstat(source.fileno()).st_size
            digest = hashlib.sha256()
            with compressor.stream_writer(output, size=size, closefd=False) as writer:
                while chunk := source.read(128 * 1024):
                    digest.update(chunk)
                    writer.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        with open_log(tmp) as (stream, expected):
            if expected != size or hashlib.file_digest(stream, "sha256").digest() != digest.digest():
                raise ValueError("journal verification failed")
        publish_new(tmp, target)
        if copy_to is not None:
            return target
        try:
            path.unlink()
        except OSError:
            # A concurrent reader on Windows can block removal. Keep just the original.
            target.unlink()
            raise
    finally:
        tmp.unlink(missing_ok=True)
    return target
