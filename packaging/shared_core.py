"""Export only reviewed code and binaries from the viewer's canonical Git tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LOCK = "packaging/shared_core.json"
GROUPS = ("app/valuation/", "app/recognition/", "rust/")
FIXED = """bid_welcome replay_failures adaptive alerts box_stream contour_cuda contour_v2 game_rules grid_geometry infer
peer refine decision/auction_edge decision/bid_preference decision/menu decision/random_clues decision/clue_value decision/information selection_evidence perf_log sampling_panel worker_schedule""".split()
MAP = {f"app/{name}.py": f"app/{name}.py" for name in FIXED}
MAP.update({"tests/test_failure_frames.py": "test_failure_frames.py",
            "app/valuation/auction_cpu.dll": "trained/auction_cpu.dll",
            "app/whole/vectors.npz": "trained/vectors.npz",
            "tests/test_complete_reveals.py": "test_complete_reveals.py",
            "tests/test_rush_resume.py": "test_rush_resume.py",
            "tests/test_catalogue_position.py": "test_catalogue_position.py",
            "tests/test_candidate_tilt.py": "test_candidate_tilt.py",
            "tests/test_clue_review.py": "test_clue_review.py",
            "tests/test_picture_review.py": "test_picture_review.py",
            "tests/test_opening_menu.py": "test_opening_menu.py",
            "tests/test_pooled_evidence.py": "test_pooled_evidence.py",
            "tests/test_residual_prices.py": "test_residual_prices.py",
            "tests/test_adaptive.py": "test_adaptive.py",
            "tests/test_bid_preference.py": "test_bid_preference.py",
            "tests/test_bid_welcome.py": "test_bid_welcome.py",
            "tests/test_evidence_equivalence.py": "test_evidence_equivalence.py",
            "tests/test_layout_recovery.py": "test_layout_recovery.py",
            "cuda/contour.cu": "cuda/contour.cu"})
for name in ("weight.ptx", "contour_cuda.ptx", "contour_v2.npz", "cells.npz",
             "position_pressure.npz", "edges.npz", "regions.npz", "items23.npz", "fingerprints.npz",
             "s_catalog.npz", "z_catalog.npz", "z_poses.npz"):
    MAP["app/models/"+name] = "trained/"+name


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def source():
    if os.getenv("AUCTION_CORE_REPO"):
        return Path(os.environ["AUCTION_CORE_REPO"])
    common = git(ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir").decode().strip()
    path = Path(common).parents[2] / "auction-lab"
    return path if (path / ".git").exists() else None


def grouped(name):
    return ((name.startswith(GROUPS[:2]) and name.endswith(".py"))
            or (name.startswith("rust/") and name.endswith(".rs")))


def export(repo, ref):
    revision = git(repo, "rev-parse", "--verify", ref+"^{commit}").decode().strip()
    tree = revision+":apps/viewer"
    names = git(repo, "ls-tree", "-r", "--name-only", tree).decode().splitlines()
    mapping = dict(MAP)
    mapping.update((n,n) for n in names if grouped(n))
    return {dst:git(repo, "show", tree+"/"+src) for src,dst in mapping.items()}


def hashes(files):
    return {k:hashlib.sha256(v).hexdigest() for k,v in files.items()}


def verify(read, names, repo=None, ref="main"):
    expected = json.loads(read(LOCK))
    required = set(MAP.values()) | {n for n in names if grouped(n)}
    if set(expected) != required:
        raise ValueError(f"Shared file inventory changed: {sorted(required ^ set(expected))}")
    actual = hashes({n:read(n) for n in required})
    for baseline in [expected] + ([hashes(export(repo, ref))] if repo else []):
        changed = [n for n in actual.keys() | baseline.keys() if actual.get(n)!=baseline.get(n)]
        if changed:
            raise ValueError(f"Shared core mismatch, run packaging/shared_core.py --sync: {sorted(changed)}")
    if (any(marker not in read("app/reader.py") for marker in
            (b"second_purchase(self,", b"cards.extra_gifts(", b"suspended_preview", b"peakThreadMs"))
            or b"archive.check_storage(" not in read("app/desktop.py")
            or b"archiveWarning" not in read("app/hud.py")):
        raise ValueError("Missing purchase, gift, transition or recording integration")
    if (b"cards.stacked_gifts(" not in read("app/reader.py")
            or b"self.book.complete_pictures(" not in read("app/reader.py")
            or b"outline_pending" not in read("app/clue_feedback.py")
            or b"def active_purchase(" not in read("app/receipts.py")):
        raise ValueError("Missing stacked gifts or receipt attribution")
    if b"desktop_stream(NATIVE)" not in read("app/desktop.py"):
        raise ValueError("Missing shared desktop stream entry")
    if (b"recovered=dark_centres(" not in read("app/manifest.py")
            or b"Evidence.reveal_from_key(self.key or ())" not in read("app/reader.py")
            or b'v,w=decision["_candidates"]' not in read("app/reader.py")):
        raise ValueError("Missing settlement, disclosure or calibrated bid integration")
    if b"scene_live.capture_live(self,closed,tiles,covered)" not in read("app/reader.py"):
        raise ValueError("Missing common evidence capture")
    if (b"native_copy(client)" not in read("app/desktop.py")
            or b"self.archive.observe(" not in read("app/desktop_core.py")
            or b"original=self.settlement_observer(" not in read("app/native_capture.py")):
        raise ValueError("Missing failure-frame integration")
    if b'if "pendingGrid" in self.p:' not in read("app/reader.py"):
        raise ValueError("Missing grid search limit handling")
    if (b"grid_suspended" not in read("app/reader.py")
            or b"namedCategories" not in read("app/reader.py")
            or b"skillCount" not in read("app/reader.py")
            or b"paired_pose(" not in read("app/item_fingerprint.py")):
        raise ValueError("Missing live reveal and grid recovery integration")
    print("Shared core verified:",len(actual),"files", "(upstream)" if repo else "(snapshot)")


def sync(repo, ref):
    if not repo:
        raise ValueError("Specify --repo for sync")
    files = export(repo, ref)
    tracked = set(git(ROOT,"ls-files").decode().splitlines())
    extra = {n for n in tracked if grouped(n)} - files.keys()
    if extra:
        raise ValueError(f"Review removed upstream modules before syncing: {sorted(extra)}")
    for name in files:
        if (ROOT/name).resolve()!=ROOT/name:
            raise ValueError(name)
    for name,data in files.items():
        (ROOT/name).write_bytes(data)
    (ROOT/LOCK).write_text(json.dumps(hashes(files),sort_keys=True,indent=2)+"\n")
    for filename in ("assets.sha256","trained.sha256"):
        path = ROOT/filename
        table = {n:h for h,n in (line.split("  ") for line in path.read_text().splitlines())}
        for src,dst in MAP.items():
            if dst.startswith("trained/"):
                table[src if filename.startswith("assets") else dst] = hashlib.sha256(files[dst]).hexdigest()
        path.write_text("".join(f"{h}  {n}\n" for n,h in sorted(table.items())))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path)
    parser.add_argument("--ref",default="main")
    parser.add_argument("--sync",action="store_true")
    args=parser.parse_args()
    repo=args.repo or source()
    if args.sync:
        sync(repo,args.ref)
    names=[p.relative_to(ROOT).as_posix() for d in GROUPS for p in (ROOT/d).rglob("*") if p.is_file()]
    verify(lambda n:(ROOT/n).read_bytes(),names,repo,args.ref)
