import tempfile
import unittest
from pathlib import Path

from augmentation import export_samples, synthetic_services
from dataset import Chat, NONE, read_data
from spans import extract


class AugmentationTests(unittest.TestCase):
    def test_templates(self):
        rows = synthetic_services([], count=1200, seed=42)
        self.assertEqual(len(rows), 1200)
        self.assertEqual(len({c.messages for c in rows}), len(rows))
        self.assertEqual(len({c.id for c in rows}), len(rows))
        self.assertTrue(300 < sum(c.target != NONE for c in rows) < 500)
        for c in rows:
            self.assertEqual(c.vertical, "Services")
            self.assertTrue(c.id.startswith("tpl:"))
            hits = [t[a:b] for seller, t in c.messages if not seller for a, b in extract(t)]
            self.assertTrue(hits)
            if c.target != NONE:
                self.assertIn(c.target, hits)

    def test_training_csv_roundtrip(self):
        rows = synthetic_services([], count=20, seed=42)
        with tempfile.TemporaryDirectory() as folder:
            export_samples(Path(folder) / "train.csv", rows)
            self.assertEqual(read_data(Path(folder), "train"), rows)

    def test_seed_and_count(self):
        rows = synthetic_services([], count=41, seed=24)
        self.assertEqual(rows, synthetic_services([], count=41, seed=24))
        self.assertNotEqual(rows, synthetic_services([], count=41, seed=25))
        self.assertEqual(synthetic_services([], count=0, seed=42), [])
        with self.assertRaises(ValueError):
            synthetic_services([], count=-1, seed=42)

    def test_safe_swaps_and_duplicate_filter(self):
        original = Chat("007", "Services", ((False, "Заплачу 5000 ₽ за работу"),), "5000 ₽")
        train = [
            original,
            Chat("b", "Services", ((False, "Дам 700"), (True, "Хочу 800")), "700"),
            Chat("c", "Services", ((False, "За 500 или 700?"),), "700"),
            Chat("d", "Services", ((False, "Скидка 900?"),), NONE),
            Chat("e", "Goods", ((False, "За 800?"),), "800"),
            Chat("f", "Services", ((True, "Цена 500"),), "500"),
        ]
        rows = synthetic_services(train, count=100, seed=42)
        swaps = [row for row in rows if row.id.startswith("cf:")]
        self.assertEqual(len(swaps), 1)
        self.assertTrue(swaps[0].id.startswith("cf:007:"))
        self.assertIn(swaps[0].target, ("4900 ₽", "5100 ₽"))
        self.assertEqual(swaps[0].messages, ((False, f"Заплачу {swaps[0].target} за работу"),))
        self.assertEqual(original.target, "5000 ₽")
        previous = Chat("new", "Services", swaps[0].messages, NONE)
        again = synthetic_services(train + [previous], count=100, seed=42)
        self.assertEqual(len(again), 100)
        self.assertNotIn(previous.messages, {c.messages for c in again})
