import importlib.util
import unittest

import numpy as np

from dataset import Chat, NONE
from service_pairs import LENGTH, Pair, encode, pairs


class PairTests(unittest.TestCase):
    def test_only_buyer_can_offer(self):
        chat = Chat("007", "Services", ((True, "Будет 7000"), (False, "За 5 000 ₽?"),
                                       (False, "Ну 6к хватит?")), "6к")
        a, b = pairs([chat])
        self.assertIn("Продавец: Будет 7000", a.left)
        self.assertIn("Ну 6к", a.right)
        self.assertEqual((a.price, b.price), ("5 000 ₽", "6к"))
        self.assertEqual((a.positive, b.positive), (False, True))

    def test_window_keeps_candidate(self):
        class Tokenizer:
            cls_token_id, sep_token_id, mask_token_id = 1, 2, 3

            def encode(self, text, **kwargs):
                return [int(word) if word.isdigit() else 4 for word in text.split()]

        for left, right in [("", "а " * 120), ("а " * 150, ""), ("а " * 150, "б " * 150)]:
            p = Pair(0, "987", left, right, True)
            ids, split, position = encode(p, Tokenizer())
            self.assertEqual(len(ids), LENGTH)
            self.assertEqual(ids[split-1], 2)
            self.assertEqual(ids[position:position+2], [3, 987])
            self.assertEqual(ids.count(987), 2)
            self.assertEqual(ids[-1], 2)


@unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
                     "Нужны зависимости из requirements-nlp.txt")
class ExperimentTests(unittest.TestCase):
    def test_matching_sampling(self):
        from cross_encoder import training_batches
        real = [Pair(i, "5", "", "", i % 4 == 0) for i in range(96)]
        extra = [Pair(i, "5", "", "", i % 4 == 0) for i in range(48)]
        labels = np.array([p.positive for p in real + extra])
        a = training_batches(real, extra, False, 42)
        b = training_batches(real, extra, True, 42)
        self.assertEqual(a.shape, (2, 64))
        self.assertTrue((a < len(real)).all())
        self.assertTrue((b[:, 48:] >= len(real)).all())
        np.testing.assert_array_equal(a[:, :48], b[:, :48])
        np.testing.assert_array_equal(labels[a], labels[b])
        self.assertTrue((labels[b].sum(axis=1) == 16).all())

    def test_answers(self):
        from cross_encoder import answers
        chats = [Chat("a", "Services", ((False, "Дам 500 или 600"),)),
                 Chat("b", "Services", ((False, "Привет"),))]
        items = pairs(chats)
        self.assertEqual(answers(chats, items, [.4, .9]), ["600", NONE])
        self.assertEqual(answers(chats, items, [.3, .2]), [NONE, NONE])


class FoldTests(unittest.TestCase):
    def test_synthetic_parents_never_cross_folds(self):
        from check_augmentation import splits

        chats = [Chat(str(i), "Services", ((False, f"Дам {1000+100*i} за работу {chr(1072+i)}"),), str(1000+100*i))
                 for i in range(10)]
        chats.extend(Chat(str(20+i), "Services", ((False, f"Доставка {i}"),), NONE)
                     for i in range(10))
        seen = []
        for train, synthetic, valid in splits(chats):
            fit_ids = {c.id for c in train}
            self.assertTrue(fit_ids.isdisjoint(c.id for c in valid))
            self.assertTrue({c.messages for c in valid}.isdisjoint(c.messages for c in synthetic))
            parents = [c.id.split(":")[1] for c in synthetic if c.id.startswith("cf:")]
            self.assertTrue(parents)
            self.assertTrue(set(parents) <= fit_ids)
            seen.extend(valid)
        self.assertCountEqual(chats, seen)

    def test_reject_duplicate_in_held_out_data(self):
        from unittest.mock import patch
        from check_augmentation import splits

        chats = [Chat(str(i), "Services", ((False, f"Дам {i}"),), str(i)) for i in range(10)]
        with patch("check_augmentation.synthetic_services", return_value=chats):
            with self.assertRaisesRegex(ValueError, "Пересечение"):
                list(splits(chats))

    def test_mining_keeps_all_positives(self):
        from service_pairs import mine

        candidates = [Pair(i, str(i), f"время {i} ", " за день", i % 8 == 0) for i in range(80)]
        selected = mine(candidates)
        self.assertEqual(len(selected), 40)
        self.assertEqual(len(set(selected)), 40)
        self.assertTrue(all(x in selected for x in candidates if x.positive))
        self.assertEqual(selected, mine(candidates))
