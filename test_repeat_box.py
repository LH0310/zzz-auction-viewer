"""Exercise the deployed lookup, including the branch with no sampler output."""
from types import SimpleNamespace
import numpy as np
from game_rules import ITEMS, WEALTHY, PUBLIC
from repeat_box import Index, lookup
from reader import Reader
from decision.final import ceiling
from valuation.posterior import distribution


def test():
    i = max((i for i, row in enumerate(ITEMS) if row[2:4] == [1, 1]), key=lambda i: ITEMS[i][-1])
    q, c, _, _, price = ITEMS[i]
    rows = [(x, 0, 1, 1, i) for x in range(10)]
    gross = 10 * price
    idx = Index()
    assert not idx.add(gross + 1, rows)
    assert not idx.add(gross, rows[:-1] + rows[:1])
    assert idx.add(gross, rows)
    assert not idx.add(gross, rows)
    tiles = [dict(x=x, y=0, w=1, h=1, q=q, c=c) for x in range(10)]
    assert not idx.match(tiles[:7], {})
    assert not idx.match(tiles[:7] * 2, {})
    assert not idx.match(tiles, {8002: price + 1})
    assert not idx.match(tiles, {8001: "C" if q != "C" else "Z"})
    assert not idx.match([dict(tiles[0], itemId=-1), *tiles[1:]], {})
    assert idx.match(tiles[:8], {"8002": price})["value"] == gross
    r = Reader.__new__(Reader)
    r.repeat_index, r.tiles, r.facts = idx, tiles, {}
    r.room, r.collection, r.audit = True, SimpleNamespace(conflict=False), {}
    r.grid_disputed, r.rules = False, PUBLIC
    assert not lookup(r, {})
    r.rules = WEALTHY
    assert not lookup(r, {"partial": True})
    r.audit["unstable_grid"] = True
    assert not lookup(r, {})
    r.audit.clear()
    r.p = dict(v=np.array([2000000, 4000000]), w=np.array([.5, .5]))
    r.box = None
    hist = r.p["_hist"] = distribution(r.p)
    info = dict(hist=hist, phase="bid", round=4)
    for _ in range(2):
        view = r.final_view(info)
        assert view["cap"] == ceiling(.9*gross + .1*3000000, WEALTHY)
        assert view["repeatBox"]["weight"] == .9 and hist["mean"] == 3000000
    assert r.choose("buy", 2, [], dict(info, phase="buy"))["mode"] == "pass"
    r.p = None
    assert r.final_view({})["cap"] == ceiling(gross, WEALTHY)
    r.facts = {8002: price + 1}
    assert "cap" not in r.final_view({})
    assert idx.add(gross + price, rows + [(10, 0, 1, 1, i)])
    assert not idx.match(tiles, {})


if __name__ == "__main__":
    test()


def test_bundled_history(tmp_path):
    import json
    from pathlib import Path
    from repeat_box import SEED, load
    from round_log import Coverage
    data = json.loads((Path(__file__).parent / "app" / SEED).read_bytes())
    assert set(data) == {"venue", "before", "boxes"}
    assert not load("20200101-000000").boxes
    for rules in (PUBLIC, WEALTHY):
        ledger = Coverage(rules)
        ledger.train_before(tmp_path, "20990101-000000-12345678")
        if rules == PUBLIC:
            assert ledger.repeat_index is None
        else:
            assert len(ledger.repeat_index.boxes) == len(data["boxes"]) == 4764
