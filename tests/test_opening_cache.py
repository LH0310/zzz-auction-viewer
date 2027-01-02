"""Exercise first-game fallback and the next settled match without live inputs."""
from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from game_rules import WEALTHY
from journal import Journal
from round_log import Coverage
from valuation.bank import Bank
from valuation.service import Evidence


def test_cold_and_incremental(tmp_path):
    journal = Journal(tmp_path)
    gate = Event()

    def bind():
        reader = SimpleNamespace(bank=Bank(room=WEALTHY.name), audit={}, sync_reach=lambda: None)
        journal.id = "20990101-000000-00000001"
        journal.prepare_opening(reader)
        assert reader.venue_loader(reader, WEALTHY) is not False
        return reader

    with patch.object(Coverage, "train_before", side_effect=lambda *_: gate.wait(10)) as scan:
        journal.warm_opening()
        try:
            cold = bind()
            assert cold.audit["openingSource"] == "base"
            assert cold.bank.pressure["n"] == 3350
            assert cold.opponents.auction_edge[1] == 1620
            assert hasattr(cold.bank, "empirical_prior")
            post = Evidence.capture("", [], {}, (0, 0)).estimate(cold.bank, (), None, 224)
            assert post["q"][2] > 0
        finally:
            gate.set()
        journal._opening.result(timeout=30)
        warm = bind()
        assert warm.audit["openingSource"] == "cached"
        assert hasattr(warm.bank, "empirical_prior")
        assert cold.bank is not warm.bank
        receipt = Future()
        sample = {"venue": WEALTHY.name, "id": "20261231-000000-00000000"}
        with patch.object(journal.coverage, "add") as add:
            journal.warm_opening(receipt)
            receipt.set_result({"sample": sample})
            journal._opening.result(timeout=30)
            add.assert_called_once_with(sample)
        assert bind().bank is not warm.bank
        scan.assert_called_once()


def test_all_venues_share_scan_not_history(tmp_path):
    from game_rules import NEWCOMER_RULES, PUBLIC, VENUES
    import json

    folder = tmp_path / "rounds"
    folder.mkdir()
    for i, rules in enumerate(VENUES.values()):
        key = f"20261231-00000{i}-00000000"
        (folder / (key + ".json")).write_text(json.dumps(dict(id=key, venue=rules.name)))

    journal = Journal(tmp_path)
    journal.id = "20990101-000000-00000001"
    def bind(rules):
        r = SimpleNamespace(bank=Bank(room=rules.name), audit={}, sync_reach=lambda: None)
        journal.prepare_opening(r)
        r.venue_loader(r, rules)
        assert journal.coverage.rules == rules and r.bank.room == rules.name
        return r

    with patch.object(Coverage, "add", autospec=True) as add:
        journal._opening = Future()
        assert not journal.opening_status()["historyReady"]
        for rules in VENUES.values():
            assert bind(rules).audit["openingSource"] == "base"
        journal._opening = None
        journal.warm_opening()
        journal._opening.result(timeout=30)
        status = journal.opening_status()
        assert status["historyReady"] and status["repeatBoxes"] > 0
        assert set(status["openingRooms"]) == set(VENUES)
        assert len(add.call_args_list) == len(VENUES)
        assert all(c.args[0].rules.name == c.args[1]["venue"] for c in add.call_args_list)
        public = bind(PUBLIC)
        assert public.audit["openingSource"] == "cached"
        assert public.repeat_index is None and public.hourly_rate is None
        assert public.opponents is None  # No observed replies in this fixture.
        assert not hasattr(public.bank, "empirical_prior")
        public_ledger = journal.coverage
        n = bind(NEWCOMER_RULES)
        assert n.audit["openingSource"] == "cached"
        assert n.repeat_index is None and not hasattr(n.bank, "empirical_prior")
        assert n.position_model is not None
        ledger = journal.coverage
        w = bind(WEALTHY)
        assert w.bank is not n.bank and w.position_model is None
        sample = dict(id="20261231-010000-00000000", venue=NEWCOMER_RULES.name)
        receipt = Future()
        receipt.set_result(dict(sample=sample))
        journal.warm_opening(receipt)
        journal._opening.result(timeout=30)
        assert add.call_count == len(VENUES)+1 and add.call_args.args == (ledger, sample)
        assert bind(NEWCOMER_RULES).bank is not n.bank
        receipt = Future()
        sample = dict(id="20261231-020000-00000000", venue=PUBLIC.name)
        receipt.set_result(dict(sample=sample))
        journal.warm_opening(receipt)
        journal._opening.result(timeout=30)
        assert add.call_count == len(VENUES)+2 and add.call_args.args == (public_ledger, sample)
        assert bind(PUBLIC).bank is not public.bank
