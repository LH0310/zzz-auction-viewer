"""Run after setup_assets.py with the default catalogue."""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from decision.menu import quote_ids, choose


def coverage():
    import numpy as np
    from game_rules import ITEMS, proven_highest
    from decision.information import quote
    from valuation.bank import Bank

    def rows(*ids):
        return [(k, 6000, False) for k in ids]

    offers = rows(2703, 2603) + [(8001, 5000, False)]
    assert quote_ids("buy", offers) == (2603, 8001)
    assert quote_ids("lot", offers) == (2703, 2603, 8001)
    assert quote_ids("buy", rows(2102, 2703, 2604)) == (2604,)
    assert quote_ids("buy", rows(2704, 2603, 2405)) == (2704, 2603, 2405)
    assert quote_ids("buy", rows(15001, 15003, 16002)) == (15003, 16002)
    assert quote_ids("buy", rows(2103, 2703, 8001), [dict(w=1,q="S")]) == (2103,2703,8001)
    assert proven_highest({8206:0}, [dict(q="S")]) == "S"
    assert proven_highest({}, [dict(q="S")]) is None
    assert proven_highest({8504:12345}, []) == "Z"
    assert proven_highest({8206:0}, []) is None
    z = next(i for i,item in enumerate(ITEMS) if item[0]=="Z")
    bank = Bank(np.array([[z]]*32))
    for tiles, facts in [([dict(q="Z")], {}), ([], {8206:1})]:
        p = bank.estimate(tiles, facts)
        with patch.object(bank, "signal", side_effect=AssertionError("already known")):
            assert quote(bank, 8001, p)[0] == 0
        assert p["_precision"][8001]["sameGrade"] == "Z"
    assert not bank.estimate([], {})["provenHighest"]
    with patch("decision.menu.quote", return_value=(9000, "")) as calls:
        view = choose(bank, {}, "buy", 1, offers, (), 0)
        assert [call.args[1] for call in calls.call_args_list] == [2603, 8001]
        assert view["cards"][0]["dominated"]


if __name__ == "__main__":
    coverage()
    print("PASS menu coverage and proven grade")
