from benchmarks.clue_perf import gate, regression, trace, visible


def test_shown_only_and_no_result():
    state = {"phase": "buy", "round": 1}
    model = {
        "phase": "buy",
        "round": 1,
        "mode": "read",
        "earlyClue": {"caps": [0, 1, 2]},
    }
    events = [
        {"event": "frame", "seq": 1, "t": 10, "state": state, "model": model},
        {"event": "display", "seq": 1, "t": 100, "action": "hold"},
        {"event": "frame", "seq": 2, "t": 1200},
        {"event": "display", "seq": 2, "t": 1300, "action": "shown"},
        {"event": "frame", "seq": 3, "t": 6100},
        {"event": "frame", "seq": 4, "t": 9600, "model": dict(model, reveal=True)},
    ]
    (row,) = trace(events, "sample")
    assert row["first"] == row["full"] == 1290
    assert row["duration"] == 6090
    assert "formal" not in row
    assert visible({"mode": "go", "buyOptions": [1, 2]})[2]
    assert visible({"mode": "pass", "readOnly": True})[2] is None


def test_performance_gate():
    fast = {"id": "a", "base": {"status": "ok", "ms": 1000}}
    late = {"id": "a", "base": {"status": "timeout", "ms": 5100}}
    assert gate([late]) == ["a"]
    assert regression([late], [fast]) == ["a"]
    assert regression([], [fast]) == ["a"]
    assert not gate([dict(late, preview=fast["base"])])
    assert gate([])


def test_kafka_first_batch_budget():
    import json
    from pathlib import Path

    from benchmarks.clue_perf import solve

    fixture = Path(__file__).resolve().parents[1] / "benchmarks" / "kafka.json"
    cases = json.loads(fixture.read_text(encoding="utf8"))
    assert {c["id"] for c in cases} == {"kafka-3-buy", "kafka-4-lot"}
    for case in cases:
        result = solve(case)
        assert not gate([result]), result
