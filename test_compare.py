import tempfile
import unittest
from pathlib import Path

from compare import compare, read_predictions
from dataset import Chat, NONE, VERTICALS


class CompareTests(unittest.TestCase):
    def test_string_ids_and_validation(self):
        chats = [Chat(key, "Goods", ((False, "За 12,5к?"),)) for key in ("007", "7")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pred.csv"
            path.write_text('chat_id,target_price\n7,NONE\n007,"12,5к"\n', encoding="utf-8")
            self.assertEqual(read_predictions(path, chats), ["12,5к", NONE])
            path.write_text("chat_id,target_price\n007,NONE\n007,NONE\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_predictions(path, chats)

    def test_identical_models_have_zero_interval(self):
        chats = [Chat(f"{v}{t}", v, (), t) for v in VERTICALS for t in (NONE, "10", "20")]
        pred = [NONE, "10", "21"] * 4
        for row in compare(chats, pred, pred).values():
            self.assertEqual(row, (0.5, 0.5, 0, 0, 0))

    def test_paired_macro_and_repeatability(self):
        chats = [Chat(v, v, (), "10") for v in VERTICALS] + [Chat("g", "Goods", (), "10")]
        old, new = ["10"] * 4 + [NONE], ["10"] * 5
        results = compare(chats, old, new)
        self.assertEqual(results, compare(chats, old, new))
        self.assertAlmostEqual(results["Goods"][2], 1 / 3)
        self.assertAlmostEqual(results["macro"][2], 1 / 12)
        self.assertEqual(results["macro"][3:], (0, 0.25))
