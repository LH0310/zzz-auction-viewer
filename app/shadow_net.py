"""NumPy inference for the two frozen now59a readouts. Only visible tile fields are encoded."""

from functools import lru_cache
from pathlib import Path
import numpy as np
from game_rules import ITEMS, GRADES


@lru_cache(1)
def weights():
    with np.load(
        Path(__file__).with_name("models") / "now59a.npz", allow_pickle=False
    ) as f:
        d = dict(f)
    for i, (q, c, w, h, p) in enumerate(ITEMS):
        if (
            GRADES[d["zs"][i]],
            d["cats"][d["cat"][i]],
            d["end"][d["size"][i]],
            d["price"][i],
        ) != (q, c, 12 * (h - 1) + w, p):
            raise ValueError("catalogue mismatch")
    return d


def features(row, d):
    scale = d["scale"].item()
    cats = list(d["cats"])
    parts = [np.zeros(i) for i in (5, 5, 5, 6, 6, 6, 9, 5, 6)]
    ng, ag, nv, cv, nc, ac, na, gd, cd = parts
    for q in row["closed"]:
        gd[GRADES.index(q)] = 1
    for c in row["cats"]:
        cd[cats.index(c)] = 1
    col = np.zeros(30)
    covered = np.zeros(121, bool)
    extent = 0
    for t in row["tiles"]:
        q, c = t.get("q"), t.get("c")
        w, h = (
            (None, None)
            if t.get("region") or t.get("dashed")
            else (t.get("w"), t.get("h"))
        )
        known = "itemId" in t
        if known:
            q, c, w, h, p = ITEMS[t["itemId"]]
        shape = bool(w and h)
        if not (q or c or shape):
            continue
        g = GRADES.index(q) + 1 if q else 0
        k = cats.index(c) + 1 if c else 0
        s = list(d["end"]).index(12 * (h - 1) + w) + 1 if shape else 0
        est = d["table"][(g * 7 + k) * 10 + s]
        val = p if known else float(est[0])
        a = w * h if shape else 0
        if g:
            ng[g - 1] += 1
            ag[g - 1] += a
            nv[g - 1] += val
        if k:
            cv[k - 1] += val
            nc[k - 1] += 1
            ac[k - 1] += a
        if shape:
            na[s - 1] += 1
            pos = t["x"] + 12 * t["y"]
            extent = max(extent, pos + d["end"][s - 1])
            covered[np.minimum(pos + d["offset"][s - 1], 120)] = True
        col[0] += val
        col[1] += val * known
        col[2] += est[1]
        col[3] = max(col[3], val)
        col[4] += int(g == 5) if known else est[2]
        col[5] += 1
        col[6] += known
        col[7] += a
        col[10] += shape and not g
        col[11] += bool(g)
        col[12] += bool(k) and not shape
        col[13] += est[3]
        if "topCell" in t and "v" in t.get("topAxes", "v"):
            col[25:29] += [val / scale, a / 9, g / 5, k / 6]
            col[29] = 1
    col[2] = np.sqrt(col[2])
    col[8] = extent
    col[9] = extent - col[7]
    col[:14] /= [scale, scale, scale, scale, 1, 30, 5, 100, 100, 50, 16, 30, 16, 100]
    m = (~covered[:120] & (np.arange(120) < extent)).reshape(10, 12)
    z = np.pad(m, 1)
    v = m[1:] & m[:-1]
    u = m[:, 1:] & m[:, :-1]
    s = v[:, 1:] & v[:, :-1]
    cavity = [
        (m & ~(z[:-2, 1:-1] | z[2:, 1:-1] | z[1:-1, :-2] | z[1:-1, 2:])).sum() / 8,
        v.sum() / 35,
        u.sum() / 35,
        s.sum() / 24,
        (u[:, 1:] & u[:, :-1]).sum() / 24,
        (v[1:] & v[:-1]).sum() / 24,
        (s[:, 1:] & s[:, :-1]).sum() / 15,
        (s[1:] & s[:-1]).sum() / 15,
        (s[1:, 1:] & s[:-1, :-1] & s[1:, :-1] & s[:-1, 1:]).sum() / 10,
        m.any(1).sum() / 10,
        m.any(0).sum() / 12,
        covered[:36].sum() / 36,
        covered[72:120].sum() / 48,
    ]
    money = np.zeros(len(d["keys"]))
    has = money.copy()
    for key, value in row["numbers"].items():
        j = list(d["keys"]).index(int(key))
        has[j] = 1
        unit = {1: 8, 3: 20, 6: 4, 7: d["median"] / 100, 5: d["median"] / 14}.get(
            d["ops"][j], scale
        )
        money[j] = np.log1p(
            (GRADES.index(value) + 1 if int(key) == 8001 else float(value)) / unit
        )
    return (
        np.concatenate(
            [
                ng / 9,
                ag / 25,
                nv / scale,
                cv / scale,
                nc / 6,
                ac / 15,
                na / 8,
                gd,
                cd,
                cavity,
                col,
                money,
                has,
                np.eye(13)[row["hero"] or 0],
            ]
        )
        .clip(-6, 12)
        .astype(np.float32)
    )


def forecast(row):
    d = weights()
    x = features(row, d)
    out = []
    for i in ("0", "1"):
        y = ((x - d[i + "centre"]) / d[i + "std"]).clip(-10, 10)
        for layer in range(0, 9, 2):
            k = i + "core." + str(layer)
            y = np.einsum("ij,j->i", d[k + ".weight"], y) + d[k + ".bias"]
            if layer < 8:
                y = y / (1 + np.exp(-y.clip(-70, 70)))
        a = np.exp(y[3:] - y[3:].max())
        out.append(a / a.sum())
    return d["levels"], np.mean(out, axis=0)
