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
            assert not hasattr(cold.bank, "empirical_prior")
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
