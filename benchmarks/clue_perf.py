"""Offline wealthy clue regression. Private logs, cases and results stay outside Git."""

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from clue_preview import eligible, grouped, price
from decision.venue_market import WealthyMarket
from game_rules import CARDS, CATS, ITEMS, WEALTHY
from selection_evidence import Reveal
from valuation.bank import Bank
from valuation.constraints import Plan
from valuation.service import Evidence, supported
from valuation.work import Cancelled, checkpoint, obsolete

MEANS = sorted(k for k in CARDS if 8500 <= k < 8600)


def dump(stream, obj):
    print(
        json.dumps(obj, ensure_ascii=False, separators=(",", ":")),
        file=stream,
        flush=True,
    )


def generate(roots):
    seen = set()
    for root in roots:
        for path in sorted(root.glob("*.json")):
            record = json.loads(path.read_bytes())
            stock = record.get("stock") or {}
            if record.get("venue") != WEALTHY.name or not stock.get("verified"):
                continue
            items = stock["items"]
            if any(not t.get("id") for t in items):
                continue
            signature = sorted((t["id"], t["x"], t["y"], t["w"], t["h"]) for t in items)
            key = hashlib.sha256(str(signature).encode()).hexdigest()[:16]
            if key in seen or not items:
                continue
            box = Bank(np.array([[t["id"] for t in items]]), room=WEALTHY.name)
            if not (
                box.total[0]
                == stock["sum"]
                == (record.get("receipt") or {}).get("value")
            ):
                continue
            seen.add(key)
            rng = random.Random(key)
            means = {
                k: round(float(box.signal(k)[0]), 2)
                for k in MEANS
                if box.signal(k)[0] > 0
            }
            order = list(means)
            rng.shuffle(order)
            # Force early intersections, leaving the remaining order random.
            front = [
                next((k for k in order if a <= k < b), None)
                for a, b in [(8509, 8515), (8515, 8520)]
            ]
            order = [k for k in front if k] + [k for k in order if k not in front]
            style = rng.choice(["hidden", "marks", "outline"])
            cats = rng.sample(CATS, 3)
            tiles = []
            for t in items:
                c = ITEMS[t["id"]][1]
                if style == "marks" and rng.random() < 0.35:
                    tiles.append({"x": t["x"], "y": t["y"], "q": t["q"], "c": c})
                if style == "outline" and c in cats:
                    tiles.append(
                        {
                            "x": t["x"],
                            "y": t["y"],
                            "q": t["q"],
                            "c": c,
                            "w": t["w"],
                            "h": t["h"],
                        }
                    )
            for n in range(1, min(len(order), 12) + 1):
                facts = {k: means[k] for k in order[:n]}
                if n <= 9 and int(key, 16) % 2:
                    facts[8206] = int(box.signal(8206)[0])
                    if n >= 3:
                        facts[8401] = int(rng.choice(box.v[0][box.q[0] == box.q.max()]))
                if not Plan(facts).likelihood(box, final=True)[0]:
                    raise ValueError(f"Generated clues contradict their box: {key}")
                yield {
                    "id": f"{key}-{n}",
                    "box": key,
                    "style": style,
                    "n": n,
                    "truth": stock["sum"],
                    "cats": cats if style == "outline" else [],
                    "tiles": tiles,
                    "facts": facts,
                    "rd": min(4, n // 3 + 1),
                    "phase": "buy" if n < 10 else "lot",
                    "ids": [2402, 8205, 14002],
                    "spent": 6000 * min(3, n // 3),
                    "reach": [1, 0.5, 0.75],
                }


@lru_cache(None)
def setup():
    return Bank(room=WEALTHY.name), WealthyMarket([])


def solve(case):
    bank, market = setup()
    reveal = (
        Reveal(tuple(case["cats"]))
        if "cats" in case
        else Reveal.recorded(case["state"])
    )
    ev = Evidence.capture(
        case.get("closed", ""),
        case["tiles"],
        {int(k): v for k, v in case["facts"].items()},
        (0, 0),
        reveal=reveal,
    )
    result = {k: case[k] for k in ("id", "box", "style", "n", "phase", "rd")}
    for fast in [False, True]:
        if fast and not eligible(ev):
            continue
        start = time.monotonic()
        limit = 3 if fast else 5
        token = obsolete.set(lambda cutoff=start + limit: time.monotonic() >= cutoff)
        out = result["preview" if fast else "base"] = {}
        try:
            if fast:
                hit = grouped(bank, ev, (), market)
                local, post = hit or (None, None)
            else:
                local = bank
                post = ev.estimate(bank, (), market, 672, seed=361182, recover=False)
            checkpoint()
            if not supported(post):
                out["status"] = "support"
            else:
                out["estimate_ms"] = round(1000 * (time.monotonic() - start))
                caps = price(
                    local,
                    post,
                    case["ids"],
                    case["phase"],
                    case["rd"],
                    tuple(case["reach"]),
                    case["spent"],
                )
                checkpoint()
                out.update(
                    status="ok" if None not in caps else "partial",
                    caps=caps,
                    error=round(float(post["w"] @ post["v"]) - case["truth"])
                    if case["truth"]
                    else None,
                )
        except Cancelled:
            out["status"] = "timeout"
        except (ArithmeticError, ValueError) as exc:
            out.update(status="error", detail=str(exc))
        finally:
            obsolete.reset(token)
            out["ms"] = round(1000 * (time.monotonic() - start))
    return result


def run(source, dest, workers, count):
    buckets = defaultdict(list)
    for line in source.open():
        c = json.loads(line)
        buckets[c["n"], c["style"]].append(c)
    cases = []
    for k, group in sorted(buckets.items()):
        group.sort(key=lambda c: hashlib.sha256(c["id"].encode()).digest())
        cases.extend(group[:count] if count else group)
    random.Random(285).shuffle(cases)
    print(len(cases), "cases", flush=True)
    with ProcessPoolExecutor(workers) as pool, dest.open("w") as stream:
        for res in pool.map(solve, cases):
            dump(stream, res)


def visible(model):
    early = model.get("earlyClue") or {}
    caps = early.get("caps") or (model.get("quickQuote") or {}).get("caps")
    if not caps:
        caps = [c.get("budget") for c in model.get("cards") or []]
    decision = None
    if not model.get("partial") and not model.get("readOnly"):
        if model.get("mode") == "pass":
            decision = "pass"
        if model.get("mode") == "go" and (model.get("slot") or model.get("buyOptions")):
            decision = str(model.get("slot") or model["buyOptions"])
    return (
        any(x is not None for x in caps),
        len(caps) == 3 and None not in caps,
        decision,
    )


def trace(records, name):
    state = model = {}
    pending, menus, finished = {}, {}, set()
    version = None
    for x in records:
        if x["event"] == "start":
            version = x.get("version")
        if x["event"] == "frame":
            state, model = x.get("state", state), x.get("model", model)
            phase, rd = state.get("phase"), state.get("round")
            if phase not in ("buy", "lot") or not rd:
                continue
            key = rd, phase
            if key in finished:
                continue
            if model.get("phase") == phase and (
                model.get("reveal")
                or model.get("secondPurchase")
                or (model.get("title") or "").startswith(
                    ("本轮已选", "已购", "竞得", "竞拍结果")
                )
            ):
                finished.add(key)
                continue
            row = menus.setdefault(
                key,
                {
                    "id": f"{name}-{rd}-{phase}",
                    "version": version,
                    "start": x["t"],
                    "phase": phase,
                    "rd": rd,
                    "hero": state.get("hero"),
                    "seen": 0,
                    "flips": 0,
                },
            )
            row["end"] = max(row.get("end", 0), x["t"])
            offers = (state.get("observed") or {}).get("offers") or []
            if (
                "case" not in row
                and len(offers) == 3
                and all(c.get("id") and not c.get("given") for c in offers)
            ):
                row["recognized"] = x["t"] - row["start"]
                row["case"] = {
                    "id": row["id"],
                    "box": name,
                    "style": "real",
                    "phase": phase,
                    "rd": rd,
                    "n": sum(8500 <= int(k) < 8600 for k in state.get("facts", {})),
                    "facts": state.get("facts", {}),
                    "tiles": state.get("tiles", []),
                    "closed": state.get("closed", ""),
                    "state": {k: state.get(k) for k in ("phase", "hero", "observed")},
                    "ids": [c["id"] for c in offers],
                    "reach": state.get("reach") or [1, 0.5, 0.75],
                    "spent": state["observed"].get("spent") or 0,
                    "truth": None,
                }
            if model.get("phase") == phase and model.get("round", rd) == rd:
                pending[x["seq"]] = row, model
        if (
            x["event"] != "display"
            or x.get("action") != "shown"
            or x.get("seq") not in pending
        ):
            continue
        row, m = pending.pop(x["seq"])
        ms = x["t"] - row["start"]
        row["seen"] += 1
        row["end"] = max(row["end"], x["t"])
        row["last"] = m.get("title")
        first, complete, action = visible(m)
        if first:
            row.setdefault("first", ms)
        cards = m.get("cards") or []
        if complete or (
            len(cards) == 3
            and first
            and all(c.get("dominated") or c.get("budget") is not None for c in cards)
        ):
            row.setdefault("usable", ms)
        if complete:
            row.setdefault("full", ms)
        if m.get("earlyClue"):
            row.setdefault("preview", ms)
        if action:
            row.setdefault("formal", ms)
            row.setdefault("choice", action)
            if row.get("last_choice", action) != action:
                row["flips"] += 1
            row["last_choice"] = action
    for row in menus.values():
        row["duration"] = row.pop("end") - row.pop("start")
        yield row


def audit(roots, dest):
    import zstandard

    seen = set()
    with dest.open("w") as out, dest.with_suffix(".hard.jsonl").open("w") as hard:
        for root in roots:
            for f in sorted(root.glob("*.zst")):
                if f.stem in seen:
                    continue
                seen.add(f.stem)
                with (
                    f.open("rb") as source,
                    zstandard.ZstdDecompressor().stream_reader(source) as z,
                ):
                    rows = trace(map(json.loads, z.read().splitlines()), f.stem)
                    for row in rows:
                        case = row.pop("case", None)
                        row["breaches"] = breaches(row)
                        if not row["seen"]:
                            row["breaches"].append("unshown")
                        if case and row["breaches"]:
                            dump(hard, case)
                        dump(out, row)


def breaches(row):
    return [
        k
        for k, limit in (("first", 1000), ("usable", 2000), ("formal", 5000))
        if row.get(k, row["duration"]) > limit
    ]


def latency(row):
    return min(
        (
            row[k]["ms"]
            for k in ("base", "preview")
            if row.get(k, {}).get("status") == "ok"
        ),
        default=None,
    )


def regression(rows, previous):
    current = {r["id"]: latency(r) for r in rows}
    return [
        r["id"]
        for r in previous
        if r["id"] not in current
        or (
            latency(r) is not None
            and (
                current[r["id"]] is None
                or current[r["id"]] > max(2000, 1.5 * latency(r))
            )
        )
    ]


def gate(rows):
    if not rows:
        return ["empty"]
    if "base" in rows[0]:
        return [r["id"] for r in rows if latency(r) is None or latency(r) > 2000]
    failures = []
    for row in rows:
        failures.extend(f"{row['id']} {k}" for k in row["breaches"])
        if row.get("flips"):
            failures.append(row["id"] + " changed")
    for bound, fraction in [(3000, 0.95), (5000, 0.99)]:
        observable = [r for r in rows if "formal" in r or r["duration"] >= bound]
        if not observable or sum(
            r.get("formal", bound + 1) <= bound for r in observable
        ) < fraction * len(observable):
            failures.append(f"formal {fraction} within {bound}ms")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["generate", "audit", "run", "check"])
    parser.add_argument("output", type=Path, help="JSONL output, or results to check")
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--per-group", type=int, default=0, help="0 runs all")
    args = parser.parse_args()
    if args.command == "check":
        rows = list(map(json.loads, args.output.open()))
        failures = (
            regression(rows, map(json.loads, args.inputs[0].open()))
            if args.inputs
            else gate(rows)
        )
        print(len(rows), "rows,", len(failures), "violations", failures[:10])
        return int(bool(failures) or not rows)
    if not args.inputs or any(not p.exists() for p in args.inputs):
        parser.error("provide existing input paths")
    if args.output.resolve() in [p.resolve() for p in args.inputs]:
        parser.error("use separate input and output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "audit":
        audit(args.inputs, args.output)
    elif args.command == "generate":
        with args.output.open("w") as stream:
            for case in generate(args.inputs):
                dump(stream, case)
    else:
        run(args.inputs[0], args.output, args.workers, args.per_group)
    if not args.output.stat().st_size:
        raise ValueError("no matching cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
