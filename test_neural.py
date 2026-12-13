import importlib.util
import unittest

from dataset import Chat, NONE


@unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
                     "Нужны зависимости из requirements-nlp.txt")
class NeuralTests(unittest.TestCase):
    def test_mask_alignment(self):
        from neural import marked
        chat = Chat("007", "Goods", ((False, "За 12,5к заберу?"),
                    (True, "За 15 000 отдам"), (False, "Максимум 13 000 ₽. <PHONE-#0> [MASK]")))
        text, prices = marked(chat)
        self.assertEqual(prices, ["12,5к", "13 000 ₽"])
        self.assertIn("продавец: за 15 000", text)
        self.assertEqual(text.count("[MASK]"), 2)

    def test_overlapping_windows(self):
        from neural import windows
        positions = [0, 5, 6, 9, 15, 23, 50, 90, 99]
        chunks = list(windows([101, 42], list(range(100)), positions, 7, 102, 24))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(w.ids) <= 24 for w in chunks))
        seen = [(w.ids[pos], i) for w in chunks for pos, i in w.markers]
        self.assertEqual(seen, list(zip(positions, range(7, 16))))

    def test_combination_and_empty_chat(self):
        from neural import Corpus
        from hybrid import combined
        from solve import Batch
        import numpy as np

        class Tokenizer:
            cls_token_id, sep_token_id, mask_token_id = 1, 2, 3

            def encode(self, text, **kwargs):
                return [3 if word == "[MASK]" else 4 for word in text.split()]

        chats = [Chat("a", "Goods", ((False, "За 10? Или 12,5к?"),)),
                 Chat("b", "Goods", ((True, "Уступлю за 20"), (False, "Дорого")))]
        batch, data = Batch(chats), Corpus(chats, Tokenizer())
        base, neural = np.array([.7, .4]), np.array([.1, .95])
        self.assertEqual(data.predictions(neural), ["12,5к", NONE])
        self.assertEqual(combined(batch, data, base, neural, weight=.5), ["12,5к", NONE])
        self.assertEqual(combined(batch, data, base, neural, weight=.25), ["10", NONE])
        for vertical in ("Services", "Realty"):
            local = [Chat("a", vertical, chats[0].messages)]
            result = combined(Batch(local), Corpus(local, Tokenizer()), base, neural)
            self.assertEqual(result, ["10"])
        data.prices.reverse()
        with self.assertRaises(ValueError):
            combined(batch, data, base, neural)
