"""Тесты контракта данных, признаков, реальных аугментаций и парного бутстрепа."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from augmentation import augment_chats, build_aug_allow, parent_id
from compare import compare, read_predictions
from dataset import Chat, NONE, VERTICALS, combined_training_set, score, submit, training_set, validate
from features import Batch, amount, candidates


def goods(key: str, text: str, target: str | None = None) -> Chat:
    return Chat(key, "Goods", ((False, text),), target)


class DataAndFeaturesTests(unittest.TestCase):
    def test_exact_f1(self):
        chats = [goods(str(i), "", t) for i, t in enumerate(["13 тысяч", NONE, "8.5к", "шесть сотен", NONE])]
        result = score(chats, ["13 тысяч", "1 лям", "8к", NONE, NONE])
        self.assertEqual(result["Goods"], (3, 3, 1, 1 / 3))
        self.assertEqual(score([goods("1", "", "12,5к")], ["12500"])["Goods"], (1, 1, 0, 0))

    def test_csv_roundtrip_and_validation(self):
        rows = [goods("007", "За 12,5к?"), goods("008", "Привет")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            submit(path, rows, ["12,5к", NONE])
            self.assertEqual(path.read_text(encoding="utf-8"), 'chat_id,target_price\n007,"12,5к"\n008,NONE\n')
            self.assertEqual(read_predictions(path, rows), ["12,5к", NONE])
            for invalid in (
                "007,NONE\n", "007,NONE\n007,NONE\n", "007,\n008,NONE\n",
                "007,12500\n008,NONE\n", "007,12,5к\n008,NONE\n",
            ):
                path.write_text("chat_id,target_price\n" + invalid, encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate(path, rows)

    def test_training_set_and_combined_training_set(self):
        a = goods("a", "За 7?", "7")
        b = goods("b", "За 8?", "8")
        c = goods("c", "За 9?", "9")
        train = [a, a, b, goods("b", "За 8?", NONE), c, goods("d", "Привет", "5")]
        val = [goods("e", "За 9?", "9"), goods("v_bad", "Привет", "5"), Chat("v_ok", "Realty", ((False, "сниму за 40000"),), "40000")]
        self.assertEqual(training_set(train, val), [a])

        combined, is_val = combined_training_set(train, val)
        self.assertEqual([x.id for x in combined], ["a", "e", "v_ok"])
        self.assertEqual(is_val.tolist(), [0, 1, 1])

    def test_sides_and_explicit_norm_val(self):
        chat = Chat("007", "Transport", (
            (True, "Цена 350 000 рублей"),
            (False, "За 300 готов забрать."),
            (False, "Ну максимум 320 тысяч."),
        ), "320 тысяч")
        cands = candidates(chat)
        self.assertEqual([x.price for x in cands], ["300", "320 тысяч"])
        self.assertEqual([x.norm_val for x in cands], [300_000.0, 320_000.0])
        batch = Batch([chat])
        self.assertEqual(batch.norm_val.tolist(), [300_000.0, 320_000.0])
        self.assertEqual(batch.x.shape[1], 111)
        self.assertEqual(candidates(Chat("008", "Goods", ((True, "За 14"), (False, "Дорого")))), [])

    def test_amount_parsing(self):
        cases = (
            ("12,5к", 12500), ("1.500.000₽", 1500000), ("1,5 млн", 1500000),
            ("12\xa0500 рублей", 12500), ("100.000 тыс", 100000), ("1’850", 1850),
            ("1 млн 250 тысяч", 1250000), ("триста сорок тысяч", 340000), ("полтора миллиона", 1500000),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(amount(text), expected)

    def test_real_augmentations_and_allow_mask_no_leak(self):
        chats = [
            Chat("c0", "Services", ((False, "Готов на 5 000 ₽"),), "5 000 ₽"),
            Chat("c1", "Goods", ((False, "За 1000 отдадите?"),), "1000"),
            Chat("c2", "Services", ((False, "Сколько стоит? У меня 300 км"),), NONE),
            Chat("c3", "Goods", ((False, "Какой год 2020 или пробег 500?"),), NONE),
            Chat("c4", "Realty", ((False, "Сниму за 45 000 в месяц"),), "45 000"),
        ]
        aug = augment_chats(chats, pos_count=4, neg_count=2, seed=42)
        self.assertTrue(aug)
        orig_msgs = {c.messages for c in chats}
        for c in aug:
            self.assertNotIn(c.messages, orig_msgs)
            self.assertIn(parent_id(c), {x.id for x in chats})
            if c.target != NONE:
                self.assertTrue(c.contains(c.target))

        folds = np.array([0, 1, 2, 3, 4], dtype=np.int32)
        all_chats, _, all_folds, is_orig, allow_masks = build_aug_allow(chats, folds, seed=42)
        ho_msgs = [{chats[i].messages for i in np.flatnonzero(folds == f)} for f in range(5)]
        for i, c in enumerate(all_chats):
            self.assertEqual(allow_masks[i] & (1 << all_folds[i]), 0)
            if is_orig[i] == 0:
                for f in range(5):
                    if (allow_masks[i] & (1 << f)) != 0:
                        self.assertNotIn(c.messages, ho_msgs[f])

    def test_paired_bootstrap_compare(self):
        chats = [Chat(f"c{i}", VERTICALS[i % 4], ((False, f"за {i + 10}"),), f"{i + 10}") for i in range(16)]
        preds = [c.target for c in chats]
        res = compare(chats, preds, preds)
        old, new, delta, lo, hi = res["macro"]
        self.assertEqual((old, new, delta, lo, hi), (1.0, 1.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
