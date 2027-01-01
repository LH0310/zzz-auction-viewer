import unittest
import numpy as np
from valuation import group_search as search


class Regression(unittest.TestCase):
    def test_reuse_and_invalidation(self):
        pool = np.arange(4)
        rate = np.ones(len(search.PRICE))
        top = int(search.PRICE[pool].max()) + 1
        search._cached_tables.cache_clear()
        self.addCleanup(search._cached_tables.cache_clear)

        def lookup(p, limit=top):
            return search._residual_tables(limit, 1, [pool], p, rate, 2, rate[p].sum())

        tables = lookup(pool)
        self.assertIs(tables, lookup(pool.copy()))
        for a, b in zip(tables, search._tables(top, 1, [pool], pool, rate, 2, 4.0)):
            np.testing.assert_array_equal(a, b)
            self.assertFalse(a.flags.writeable)
        self.assertIsNot(tables, lookup(pool[::-1]))
        rate[0] = 0.5
        self.assertIsNot(tables, lookup(pool))
        self.assertIsNot(lookup(pool, 66000), lookup(pool, 66000))
        self.assertLessEqual(search._cached_tables.cache_info().currsize, 2)


if __name__ == "__main__":
    unittest.main()
