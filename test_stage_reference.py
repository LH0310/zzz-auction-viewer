"""The optional display must not use the current or a future settlement."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))

from round_log import Coverage
from game_rules import NEWCOMER_RULES, CATS

state = dict(room=True, venue=NEWCOMER_RULES.name, hero=5, observed=dict(skill_categories=[CATS[0]]))
model = dict(phase="buy", cards=[1], round=1, q=[100, 150, 200, 300],
             gridNote="已按整类揭示估值（" + CATS[0] + "）")
history = Coverage(NEWCOMER_RULES)
for value in [100, 300]:
    for i in range(16):
        history.learn_reference(str(100+i), "1/buy", dict(model, hero=5), value)
    assert history.reference("111", state, model) is None
    result = history.reference("112", state, model)
    assert result["samples"] == 12
    assert 0 < (result["gross"] - 200) * (1 if value > 200 else -1) <= 30
    assert model["q"] == [100, 150, 200, 300]
    for data in [dict(partial=True), dict(gridNote="遮挡"), dict(phase="bid"), dict(round=2)]:
        assert history.reference("112", state, dict(model, **data)) is None
    assert history.reference("112", dict(state, issue=True), model) is None
print("PASS calibrated display, temporal isolation and conflicts")
