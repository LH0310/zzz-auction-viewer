"""Exercise the deployed lookup, including the branch with no sampler output."""
from types import SimpleNamespace
import numpy as np
from game_rules import ITEMS, WEALTHY, PUBLIC
from repeat_box import Index, blend, lookup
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
    r = Reader()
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
        assert view["cap"] == ceiling(gross, WEALTHY)
        assert view["q"] == [gross] * 4
        assert view["repeatBox"]["weight"] == 1 and hist["mean"] == 3000000
    assert r.choose("buy", 2, [], dict(info, phase="buy"))["mode"] == "pass"
    r.p = None
    assert r.final_view({})["cap"] == ceiling(gross, WEALTHY)
    r.facts = {8002: price + 1}
    assert "cap" not in r.final_view({})
    assert idx.add(gross + price, rows + [(10, 0, 1, 1, i)])
    assert not idx.match(tiles, {})


def test_weight_boundaries():
    post = dict(v=np.array([2_000_000, 4_000_000]), w=np.array([.5, .5]))
    hist = post["_hist"] = distribution(post)
    hit = dict(value=8_000_000, visible=8, score=8, gap=5)
    info = dict(hist=hist)
    mixed = blend(info, hit, post)
    assert info["repeatBox"]["weight"] == 1
    assert info["q"] == [hit["value"]] * 4
    assert info["hist"]["mean"] == hit["value"]
    assert mixed["v"].tolist() == [hit["value"]] and mixed["w"].tolist() == [1.]

    # A smaller lead or a partial match still needs the normal posterior.
    for weaker in (dict(hit, gap=4), dict(hit, score=9, visible=10)):
        info = dict(hist=hist)
        mixed = blend(info, weaker, post)
        assert info["repeatBox"]["weight"] == .9
        assert info["hist"]["mean"] == 7_500_000
        assert mixed["v"].tolist() == [7_400_000, 7_600_000]
    assert post["v"].tolist() == [2_000_000, 4_000_000] and hist["mean"] == 3_000_000

    # A stale snapshot cannot authorize even a strong match.
    stale = dict(hist=hist.copy())
    assert blend(stale, hit, post) is None and "repeatBox" not in stale
    fallback = {}
    blend(fallback, dict(hit, gap=4), None)
    assert fallback["repeatBox"]["weight"] == 1 and fallback["q"] == [hit["value"]] * 4


if __name__ == "__main__":
    test_weight_boundaries()
    test()


def test_bundled_history(tmp_path):
    import json
    from pathlib import Path
    from repeat_box import SEED, load
    from round_log import Coverage
    data = json.loads((Path(__file__).parents[1] / "app" / SEED).read_bytes())
    assert set(data) == {"venue", "before", "boxes"}
    assert not load("20200101-000000").boxes
    for rules in (PUBLIC, WEALTHY):
        ledger = Coverage(rules)
        ledger.train_before(tmp_path, "20990101-000000-12345678")
        if rules == PUBLIC:
            assert ledger.repeat_index is None
        else:
            assert len(ledger.repeat_index.boxes) == len(data["boxes"]) == 4764


def test_strong_match_before_mean_workers():
    from unittest.mock import Mock, patch
    from presentation import PriceAxis
    from valuation.bank import Bank
    from valuation.service import Evidence

    i = next(j for j, row in enumerate(ITEMS) if row[2:4] == [1, 1])
    grade, category, _, _, price = ITEMS[i]
    reader = Reader()
    reader.repeat_index = Index()
    assert reader.repeat_index.add(10 * price, [(x, 0, 1, 1, i) for x in range(10)])
    reader.room, reader.rules, reader.venue = True, WEALTHY, WEALTHY.name
    reader.bank = Bank(room=WEALTHY.name)
    reader.price_axis = PriceAxis(WEALTHY.name)
    reader.stream = Mock()
    reader.facts = {8515: price}
    for phase, n in [('lot', 8), ('buy', 10), ('pub', 10), ('bid', 10)]:
        reader.phase, reader.audit, reader.issue = phase, {}, None
        reader.current = [dict(x=x,y=0,w=1,h=1,q=grade,c=category) for x in range(n)]
        evidence = Evidence.capture('', reader.current, reader.facts, (0,0))
        with patch('reader.scene_live.capture_live', return_value=evidence):
            info = reader.update(None)
        if phase == 'bid':
            info = reader.final_view(info)
        elif phase != 'pub':
            assert reader.choose(phase, 3, [], info)['mode'] == 'pass'
            reader.audit['lot_pending'] = 2
            assert reader.choose(phase, 3, [], info)['lotPending'] == 2
        assert info['repeatBox']['score'] == n and info['q'] == [10 * price] * 4
    reader.stream.first.assert_not_called()
    reader.facts = {8515: price + 50}
    reader.phase, reader.audit = 'buy', {}
    reader.stream.first.return_value = None
    evidence = Evidence.capture('', reader.current, reader.facts, (0,0))
    with patch('reader.scene_live.capture_live', return_value=evidence):
        assert 'repeatBox' not in reader.update(None)
    reader.stream.first.assert_called_once()
