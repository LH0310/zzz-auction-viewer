"""Build identity stays numeric for log readers and local upgrades."""
import re

PUBLIC_VERSION = "v1.2.0"
# Numeric compatibility key for legacy logs, derived only from the public release.
_major, _minor, _patch = map(int, (PUBLIC_VERSION or "v0.0.0")[1:].split("."))
BUILD = _major * 10000 + _minor * 100 + _patch
VERSION = f"v{BUILD}"
JOURNAL_VERSION = f"{BUILD}.0"
_REVISION = "$Format:%H$"
COMMIT = _REVISION if re.fullmatch(r"[0-9a-f]{40,64}", _REVISION) else None


def display_version(public, build):
    if public is None:
        return f"dev-{build}"
    if not re.fullmatch(r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", public):
        raise ValueError("Expected public version vMAJOR.MINOR.PATCH")
    return public


DISPLAY_VERSION = display_version(PUBLIC_VERSION, BUILD)


def identity():
    return dict(build=BUILD, publicVersion=PUBLIC_VERSION, commit=COMMIT)


if __name__ == "__main__":
    print(DISPLAY_VERSION)
