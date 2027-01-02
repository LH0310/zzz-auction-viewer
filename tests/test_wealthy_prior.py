from hashlib import sha256
import numpy as np
from wealthy_prior import before, edge, included


def test_cutoff_and_online_edge():
    assert before("20270102-182022-ffffffff") is None
    d = before("20270102-182023-00000000")
    assert (len(d["ids"]), int(d["n"]), int(d["games"])) == (1633, 3350, 1620)
    assert len(d["screened"]) == 1872 and set(d["ids"]) <= d["screened"]
    key = "20270101-000000-00000000"
    d = dict(d, screened={sha256(key.encode()).hexdigest()[:32]})
    assert included(d, key)
    bid = dict(own=True, stage=3, price=5100000, reply=True)
    orig, n, _ = edge(d, [(key, bid)], {key: 6000000})
    np.testing.assert_array_equal(orig, d["beta"])
    assert n == 1620
    new, n, _ = edge(d, [("later", bid)], {"later": 6000000})
    assert n == 1621 and np.linalg.norm(new - orig) > 0
    np.testing.assert_array_equal(orig, d["beta"])
