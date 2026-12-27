"""Invert the displayed whole-box unit price before drawing any individual items."""

import math

import numpy as np

from game_rules import GRADES, ITEMS
from grid_geometry import FULL, free_mask
from .posterior import quantiles

UNIT = math.gcd(*(p for *_, p in ITEMS))
CAPACITY = FULL.bit_count()


def totals(value, minimum=1, upper=CAPACITY, floor=0, ceiling=math.inf):
    # Preserve the display rounding interval, including omitted zeros.
    out = {}
    for n in range(minimum, upper + 1):
        total = round(n * value / UNIT) * UNIT
        if floor <= total <= ceiling and abs(n * value - total) <= 0.00501 * n:
            out[n] = total
    return out


def amounts(tiles, facts, closed=""):
    """A marker fixes the top left but guarantees only one occupied cell."""
    value = float(facts[8002])
    if not math.isfinite(value) or value <= 0:
        raise ValueError("全箱每格均价待复核")
    # The occupied cells are a row-major prefix of the board. Even a
    # lone point at slot 94 therefore rules out totals with 93 cells.
    minimum = max(1, (FULL ^ free_mask(tiles)).bit_length())
    top = facts.get(8001, GRADES[-1])
    if top not in tuple(GRADES):
        raise ValueError("最高品质待复核")
    upper = CAPACITY
    certain = {8002}
    if 8001 in facts:
        certain.add(8001)
    known_count = known_area = 0
    full = True
    for j, grade in enumerate(GRADES):
        group = [t for t in tiles if t.get("q") == grade]
        count = facts.get(8202 + j)
        cells = facts.get(8101 + j) if j else None
        area = sum(t.get("w", 1) * t.get("h", 1) for t in group)
        shaped = all(t.get("w") and not t.get("region") for t in group)
        observed = grade in closed and shaped
        if count is not None:
            certain.add(8202 + j)
        if cells is not None:
            certain.add(8101 + j)
        if observed or j > GRADES.index(top):
            if (
                (j > GRADES.index(top) and group)
                or count not in (None, len(group))
                or cells not in (None, area)
            ):
                raise ValueError(grade + " 级数量或占格与格盘冲突")
            count, cells = len(group), area
        if count is not None and (count < len(group) or (not count and cells)):
            raise ValueError(grade + " 级件数与格盘冲突")
        n = max(len(group), count or 0, int(facts.get(8001) == grade))
        if count is not None and n > count:
            raise ValueError("最高品质与件数冲突")
        low = area + n - len(group)
        if count == len(group) and shaped:
            if cells is not None and cells != area:
                raise ValueError(grade + " 级占格与格盘冲突")
            cells = area
        if cells is not None and low > cells:
            raise ValueError(grade + " 级占格与格盘冲突")
        known_count += n
        known_area += low if cells is None else cells
        full &= cells is not None
    minimum = max(minimum, known_area)
    if full:
        upper = min(upper, known_area)
    if 8201 in facts:
        n = int(facts[8201])
        if n < max(known_count, len(tiles)):
            raise ValueError("全箱件数与已知物品冲突")
        certain.add(8201)
        minimum = max(minimum, known_area + n - known_count)
        if n == len(tiles) and all(t.get("w") and not t.get("region") for t in tiles):
            upper = min(upper, sum(t["w"] * t["h"] for t in tiles))
    # An exact ID and disclosed subtotals give lower bounds without
    # double counting overlapping categories, qualities and pictures.
    groups = [range(8301, 8306), range(8306, 8312)]
    floor = sum(ITEMS[t["itemId"]][4] for t in tiles if "itemId" in t)
    for t in tiles:
        if "itemId" not in t:
            continue
        q, c, w, h, _ = ITEMS[t["itemId"]]
        if (
            t.get("q") not in (None, q)
            or t.get("c") not in (None, c)
            or (t.get("w"), t.get("h")) != (w, h)
        ):
            raise ValueError("图标与轮廓不符")
    for key in (8401, 8402):
        if key in facts:
            floor = max(floor, facts[key])
            certain.add(key)
    ceiling = math.inf
    for subset in groups:
        subtotal = sum(facts.get(k, 0) for k in subset)
        floor = max(floor, subtotal)
        certain.update(k for k in subset if k in facts)
        if all(k in facts for k in subset):
            ceiling = min(ceiling, subtotal)
    if tiles and all("itemId" in t for t in tiles) and facts.get(8201) == len(tiles):
        ceiling = min(ceiling, sum(ITEMS[t["itemId"]][4] for t in tiles))
    out = totals(value, minimum, upper, floor, ceiling)
    if not out:
        # A pinned cell below the only possible invoice is a conflict,
        # never grounds to place a bid on an unverified reading.
        raw = totals(value)
        if len(raw) == 1:
            count, price = next(iter(raw.items()))
            extent = (FULL ^ free_mask(tiles)).bit_length()
            if count < extent:
                raise ValueError(
                    f"格盘冲突（至少{extent}格）· 仅均价推得{count}格={price:,}币"
                )
        raise ValueError("全箱均价与已知占格不相容，请核对小数或格盘")
    return out, certain


def marginal(bank, facts, support, model, closed):
    """A distribution over totals only, without inventing Monte Carlo draws."""
    table, seen = support
    area = np.array(list(table))
    gross = np.array(list(table.values()), dtype=np.int64)
    weights = np.asarray(bank.layout.occupancy_weight(area), dtype=float)
    weights = np.maximum(weights, 1e-300)
    weights /= weights.sum()
    if (
        model is not None
        and getattr(model, "rules", None)
        and model.rules.name != bank.room
    ):
        raise ValueError("场次与估值先验不一致")
    return dict(
        cellPrice=dict(
            unit=facts[8002],
            cells=area.tolist(),
            totals=gross.tolist(),
            exact=len(table) == 1,
            expectedCells=float(area @ weights),
        ),
        v=gross,
        w=weights,
        q=quantiles(gross, weights, (0.1, 0.25, 0.5, 0.9)),
        ess=0,
        layouts=0,
        floor=int(gross.min()),
        closed=closed,
        solver="unit-price",
        seen=seen,
        room=bank.room,
        opponents=model,
    )
