import unittest
import numpy as np
from types import SimpleNamespace
from valuation.constraints import draw, Scope, Slots


class Regression(unittest.TestCase):
    def test_high_four_mean(self):
        # 13 items x 1.55 M exceeds the old 400,000-unit dense cutoff.
        layout=SimpleNamespace(items=[('S','cat',2,2,v) for v in [1500000,1550000,1600000]],
                               freq=np.ones(3),pool=lambda *a:[(None,None,None,None,(0,1,2))])
        ids=np.zeros((192,13),dtype=np.int64)
        shape=np.tile(np.arange(13),(192,1))
        for mean in [1550000,1550050]:
            res,w=draw(Scope(5,4,mean=mean),Slots(layout,[]),ids,shape,
                       np.zeros_like(ids,bool),np.ones(len(ids)),np.random.default_rng(8))
            if mean==1550000:
                self.assertTrue((w>0).all())
                self.assertTrue((np.array([1500000,1550000,1600000])[res].sum(1)==13*mean).all())
            else:self.assertFalse(w.any())


if __name__ == "__main__":
    unittest.main()
