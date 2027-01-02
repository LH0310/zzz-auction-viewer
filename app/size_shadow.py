"""Live size prior and manual-only terminal replay."""
import json
from pathlib import Path
import sys
import time

from viewer_version import JOURNAL_VERSION, VERSION

SEED = 259831
N = 896


def save(dest, record):
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(dest)


def reset_size(bank):
    base = bank.__dict__.pop("_size_base", None)
    if base is not None:
        bank.layout = base


def learn(bank, items, key, seed=None):
    from copy import copy
    import numpy as np
    from game_rules import ITEMS, WEALTHY
    from valuation.venue import GRADE, SHAPES, SIZE

    reset_size(bank)
    if bank.room != WEALTHY.name:
        return []
    counter = np.zeros((5, len(SHAPES)))
    keys = []
    if seed is not None:
        counter += seed["size"]
    for k, (room, slots, blocked) in sorted(items.data.items()):
        if k[:15] >= key[:15] or room != WEALTHY.name or blocked or not slots:
            continue
        if items.reviews[k].get("status") != "accepted" or not all(
            s and len({tuple(ITEMS[i]) for i in s}) == 1 for s in slots
        ):
            continue
        ids = [s[0] for s in slots]
        np.add.at(counter, (GRADE[ids], SIZE[ids]), 1)
        keys.append(k)
    if not keys and seed is None:
        return []
    f = bank.layout.freq
    rate = f.copy()
    for grade in (2, 3, 4):
        mask = GRADE == grade
        prob = np.bincount(SIZE[mask], weights=f[mask] / f[mask].sum(), minlength=len(SHAPES))
        n = counter[grade]
        ratio = (n + 256 * prob) / (n.sum() + 256) / np.where(prob > 0, prob, 1)
        rate[mask] *= ratio[SIZE[mask]].clip(.75, 1.25)
        rate[mask] *= f[mask].sum() / rate[mask].sum()
    if not np.isfinite(rate).all() or np.any(rate < 0):
        return []
    bank._size_base = bank.layout
    bank.layout = copy(bank.layout)
    bank.layout.freq = rate
    return keys


def replay(folder, key, stages):
    from types import SimpleNamespace
    import numpy as np
    from game_rules import WEALTHY
    from journal import Journal
    from round_log import Coverage
    from valuation.bank import Bank
    from valuation.service import Evidence, calibration_bias, supported
    from valuation.posterior import quantiles

    bids = [(int(k[0]), p["last"]) for k,p in stages.items() if k.endswith("/bid")]
    if not bids:
        return dict(status="no_bid")
    rd, s = max(bids, key=lambda row: row[1]["t"])
    c = Coverage(WEALTHY)
    c.train_before(folder, key[:15])
    j = Journal()
    j.id, j.coverage = key, c
    result = dict(seed=SEED, samples=N, frame=s["t"], round=rd, status="paired")
    for name in ("control", "size"):
        r = SimpleNamespace(bank=Bank(room=WEALTHY.name))
        j.bind(r, WEALTHY, size_learning=False)
        if name == "size":
            keys = learn(r.bank, c.items, key)
            result.update(history=len(keys), lastTrainingId=keys[-1] if keys else None)
        bias = calibration_bias("bid", rd, s["hero"], s["closed"], s.get("unstable"), {}, r.bias)
        ev = Evidence.capture(s["closed"], s["tiles"], {int(k): v for k,v in s["facts"].items()},
                              bias, **Evidence.recorded(s))
        p = ev.estimate(r.bank, r.room_values, r.opponents, samples=N, seed=SEED)
        if not supported(p):
            return dict(result, status=name+"_unsupported")
        if p.get("cellPrice") or not hasattr(p.get("source"), "ids"):
            return dict(result, status=name+"_no_candidates")
        v, w = p["v"], p["w"]
        if not np.isclose(w.sum(), 1):
            raise ValueError("unscaled weights")
        lo, hi = quantiles(v, w, (.1, .9))
        result[name] = dict(mean=float(v @ w), lo=float(lo), hi=float(hi),
                            ess=float(p["ess"]), p10m=float(w[v>=10000000].sum()))
    return result


def score(folder, game):
    from stock import amount
    result = replay(folder, game["id"], game["stages"])
    truth = amount(game) if game.get("valueEligible") else None
    if result["status"] == "paired":
        if not truth:
            return dict(result, status="no_truth")
        result["truth"] = int(truth)
        for name in ("control","size"):
            arm = result[name]
            arm.update(error=arm["mean"] - truth, covered=arm["lo"] <= truth <= arm["hi"])
    return result


def run(folder):
    import journal
    from game_rules import WEALTHY, recorded_venue, current_match

    out = folder / "size-shadow" / VERSION
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted((folder / "rounds").glob("*.json")):
        if path.is_symlink() or not journal.NAME.fullmatch(path.stem) or (out / path.name).exists():
            continue
        try:
            g = json.loads(path.read_bytes())
        except (ValueError, OSError):
            continue
        if g.get("version") != JOURNAL_VERSION or path.stem != g.get("id"):
            continue
        if not current_match(g) or recorded_venue(g) != WEALTHY.name:
            continue
        try:
            result = score(folder, g)
        except Exception as exc:
            result = dict(status="error", reason=type(exc).__name__)
        save(out / path.name, dict(result, id=path.stem, version=VERSION))
    save(out / "status.json", dict(version=VERSION, state="idle", checked=time.time()))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
