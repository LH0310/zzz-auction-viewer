"""No data files beyond the normal catalogue are needed."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from decision.information import quote
from decision.random_clues import duplicate_risk
from game_rules import GRADES

for i in range(2, len(GRADES)):
    total, mean = 8301 + i, 8500 + i
    for k, other in [(total, mean), (mean, total)]:
        assert quote(None, k, dict(seen={8202 + i, other}))[0] == 0
        assert quote(None, k, dict(seen={other}, closed=GRADES[i]))[0] == 0
        post = dict(seen={other}, closed=GRADES[i], regions=[GRADES[i]], cellPrice=dict(exact=False))
        assert "格数分布" in quote(None, k, post)[1]

post = dict(at=np.array([[1, 2], [2, 3]]), visible_positions=[1, 2],
            known_categories=[1], w=np.array([.6, .4]))
ties = np.ones((2, 2), bool)
assert duplicate_risk(post, ties, 6) == .3
assert duplicate_risk(post, ties, 7) == 0
assert duplicate_risk({}, ties, 6) is None
print("PASS redundant totals and probabilities of known ties")
