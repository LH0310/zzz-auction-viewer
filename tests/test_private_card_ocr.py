import unittest


class Regression(unittest.TestCase):
    def test_retry_title(self):
        from recognition.cards import retry_private_title,CARDS,CARD_TITLES
        def read(a,b):
            return retry_private_title(None,1,lambda *_:[(CARD_TITLES[a],.93),('',0),(CARD_TITLES[b],.92),('',0)])
        # Display labels can be abbreviated. Only the OCR lexicon matches the HUD.
        self.assertEqual(CARD_TITLES[2301], "随机显示1件藏品的品质和轮廓")
        for k in CARDS:
            with self.subTest(card=k):
                self.assertEqual(read(k,k),k)
        self.assertIsNone(read(7005,2301))

        self.assertIsNone(retry_private_title(None, 0, lambda *_: []))
        self.assertIsNone(retry_private_title(None, 2, lambda *_: [
            (CARD_TITLES[2301], .79), ('', 0), (CARD_TITLES[2301], .99), ('', 0)
        ]))


if __name__ == "__main__":
    unittest.main()
