import tempfile
import unittest
from pathlib import Path

from dataset import Chat, NONE, score, submit, training_set, validate
from features import amount, candidates


def goods(key, text, target=None):
    return Chat(key, "Goods", ((False, text),), target)


class SolutionTests(unittest.TestCase):
    def test_exact_f1(self):
        chats = [goods(str(i), "", t) for i, t in enumerate(["13 тысяч", NONE, "8.5к", "шесть сотен", NONE])]
        result = score(chats, ["13 тысяч", "1 лям", "8к", NONE, NONE])
        self.assertEqual(result["Goods"], (3, 3, 1, 1/3))
        self.assertEqual(score([goods("1", "", "12,5к")], ["12500"])["Goods"], (1, 1, 0, 0))

    def test_csv_roundtrip(self):
        rows = [goods("007", "За 12,5к?"), goods("008", "Привет")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            submit(path, rows, ["12,5к", NONE])
            self.assertEqual(path.read_text(encoding="utf-8"), 'chat_id,target_price\n007,"12,5к"\n008,NONE\n')
            for invalid in ("007,NONE\n", "007,NONE\n007,NONE\n", "007,\n008,NONE\n",
                            "007,12500\n008,NONE\n", "007,12,5к\n008,NONE\n"):
                path.write_text("chat_id,target_price\n" + invalid, encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate(path, rows)

    def test_overlap(self):
        a = goods("a", "За 7?", "7")
        b = goods("b", "За 8?", "8")
        c = goods("c", "За 9?", "9")
        train = [a, a, b, goods("b", "За 8?", NONE), c, goods("d", "Привет", "5")]
        self.assertEqual(training_set(train, [goods("e", "За 9?", "9")]), [a])

    def test_sides(self):
        chat = Chat("007", "Transport", ((False, "За 12 тысяч заберу."),
                                        (True, "Могу за 14."), (False, "Ну максимум 13 тысяч.")))
        self.assertEqual([x.price for x in candidates(chat)], ["12 тысяч", "13 тысяч"])
        self.assertEqual(candidates(Chat("008", "Goods", ((True, "За 14"), (False, "Дорого")))), [])

    def test_scale(self):
        self.assertEqual(amount("12,5к"), 12500)
        self.assertEqual(amount("1.500.000₽"), 1500000)
        self.assertEqual(amount("1,5 млн"), 1500000)
        self.assertEqual(amount("12\xa0500 рублей"), 12500)


class SelectionTests(unittest.TestCase):
    def test_budget_and_unrelated_prices(self):
        from solve import Batch, predict, THRESHOLDS
        chats = [Chat(str(i), "Services", ((False, text),)) for i, text in enumerate((
            "Бюджет на услугу от: 1000\nБюджет на услугу до: 1 500₽",
            "Доставка стоит 400 рублей?", "Я купил за 900", "Скидка 300?",
            "Бюджет 20 человек", "Добрый день",
        ))]
        batch = Batch(chats)
        winners = batch.best([.95, .4, .9, .92, .91, .2])
        self.assertEqual(predict(chats, winners, THRESHOLDS), ["1 500₽"] + [NONE]*5)

    def test_maximum_and_threshold(self):
        from solve import Batch, predict, THRESHOLDS
        chats = [goods("1", "За 12,5к? Или 13 тысяч?"), goods("2", "А 500?")]
        batch = Batch(chats)
        self.assertEqual(predict(chats, batch.best([.63, .91, .1]), THRESHOLDS), ["13 тысяч", NONE])
