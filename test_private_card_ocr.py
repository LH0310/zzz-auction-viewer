import unittest


class Regression(unittest.TestCase):
    def test_retry_title(self):
        from recognition.cards import retry_private_title,CARDS
        def read(a,b):
            return retry_private_title(None,1,lambda *_:[(CARDS[a]['label'],.93),('',0),(CARDS[b]['label'],.92),('',0)])
        self.assertEqual(read(2301,2301),2301)
        self.assertIsNone(read(7005,2301))

        self.assertIsNone(retry_private_title(None, 0, lambda *_: []))
        self.assertIsNone(retry_private_title(None, 2, lambda *_: [
            (CARDS[2301]['label'], .79), ('', 0), (CARDS[2301]['label'], .99), ('', 0)
        ]))


if __name__ == "__main__":
    unittest.main()
