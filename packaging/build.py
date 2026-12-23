"""Build the single-file Windows installer from an audited git tree and clean runtime."""

import os, subprocess, shutil, sys, hashlib, tempfile, zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
runtime, geos, target = (Path(arg).resolve() for arg in sys.argv[1:])
with tempfile.TemporaryDirectory() as tmp:
    stage = Path(tmp)
    shutil.copyfile(runtime, stage / "runtime.zip")
    subprocess.run(
        [
            "git",
            "archive",
            "--format=zip",
            "--output",
            str(stage / "viewer.zip"),
            "HEAD",
        ],
        cwd=root,
        check=True,
    )
    with zipfile.ZipFile(stage / "viewer.zip", "a") as z:
        sys.path.insert(0,str(root/"packaging"))
        import shared_core
        assert not any(
            "PRIVATE" in n or n.endswith((".sqlite3", ".jsonl", ".env"))
            for n in z.namelist()
        )
        (stage / "launcher.go").write_bytes(z.read("packaging/launcher.go"))
        # Use exactly the same committed version as the packaged application.
        import runpy
        module = stage / "viewer_version.py"
        module.write_bytes(z.read("app/viewer_version.py"))
        info = runpy.run_path(str(module))
        version = info["DISPLAY_VERSION"]
        # A local test build may follow an unmerged core commit. A tagged
        # distribution always verifies against main when upstream is present.
        ref = os.getenv("AUCTION_DEV_CORE_REF", "main") if info["PUBLIC_VERSION"] is None else "main"
        repo = shared_core.source()
        if ref != "main" and repo is None:
            raise ValueError("Missing development core repository")
        shared_core.verify(z.read, z.namelist(), repo, ref)
        if not info["COMMIT"]:
            raise ValueError("Missing Git archive revision")
        expected = f"AuctionViewer-{version}-win-x64.exe"
        if target.name != expected:
            raise ValueError(f"Expected output filename {expected}")
        z.writestr(zipfile.ZipInfo("packaging/geos-3.14.1.tar.bz2"), geos.read_bytes())
    subprocess.run(
        [
            "go",
            "build",
            "-trimpath",
            "-buildvcs=false",
            f"-ldflags=-s -w -X main.displayVersion={version}",
            "-o",
            str(target),
            "launcher.go",
        ],
        cwd=stage,
        env=dict(os.environ, GOOS="windows", GOARCH="amd64", CGO_ENABLED="0"),
        check=True,
    )
print(hashlib.sha256(target.read_bytes()).hexdigest(), target.name)
