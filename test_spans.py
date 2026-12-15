import unittest

from spans import extract


class SpanTests(unittest.TestCase):
    def fragments(self, text):
        spans = extract(text)
        self.assertEqual(spans, sorted(set(spans)))
        for start, end in spans:
            self.assertTrue(0 <= start < end <= len(text))
        return [text[start:end] for start, end in spans]

    def test_numeric(self):
        for price in (
            "13 тысяч", "12,5к", "1.5 млн", "4 500 000", "2.400.000₽",
            "16\xa0000\xa0₽", "18 Т. Р.", "7 тыс. рублей", "3 млн 200 тысяч",
        ):
            with self.subTest(price=price):
                self.assertEqual(self.fragments(f"За {price}?"), [price])

    def test_words(self):
        for price in ("Миллион", "полтора", "шесть сотен", "пятьдесят тысяч рублей",
                      "двести шестьдесят", "один миллион восемьсот руб"):
            with self.subTest(price=price):
                self.assertEqual(self.fragments(f"До {price}"), [price])

    def test_ranges_and_lists(self):
        self.assertEqual(self.fragments("от 5 до 9 тысяч, 10к дорого"), ["5", "9 тысяч", "10к"])
        self.assertEqual(self.fragments("10-12,5к"), ["10", "12,5к"])
        self.assertEqual(self.fragments("500, 600, 700"), ["500", "600", "700"])
        self.assertEqual(self.fragments("за 500, 2 штуки"), ["500", "2"])

    def test_masking(self):
        self.assertEqual(self.fragments(r"<ADDRESS_HOUSE-#10>\uD83C\uDF38 за 25?"), ["25"])
        self.assertEqual(self.fragments("Торг есть? <PHONE-#0>"), [])
        self.assertEqual(self.fragments("🙋 200 или 200"), ["200", "200"])

    def test_ambiguous_units(self):
        self.assertEqual(self.fragments("900 руб."), ["900 руб", "900 руб."])
        self.assertEqual(self.fragments("600₽/час"), ["600₽", "600₽/час"])
        self.assertEqual(self.fragments("за 50 в месяц?"), ["50", "50 в месяц"])
        self.assertEqual(self.fragments("за 27+ ку?"), ["27", "27+ ку"])

    def test_apostrophe_and_redundant_thousand(self):
        self.assertEqual(self.fragments("За 1’850 отдадите?"), ["1’850"])
        self.assertEqual(self.fragments("За 1'5?"), ["1'5"])
        self.assertEqual(self.fragments("за 300 000 т отдашь"), ["300 000", "300 000 т"])
