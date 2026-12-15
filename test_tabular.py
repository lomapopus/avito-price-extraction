"""Тесты табличного модуля (CSR-упаковка, TF-IDF из счётчиков без утечек)."""
import unittest

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from tabular import load_csr, pack_csr, tfidf_from_counts


class TabularTests(unittest.TestCase):
    def test_csr_roundtrip_and_tfidf_equivalence(self):
        fit_txt = [
            "заберу за 5000 рублей сегодня",
            "готов заплатить 5000 если привезете",
            "сколько стоит доставка 500 рублей?",
            "предлагаю 5000 рублей максимум",
            "не подходит 3000 слишком дорого",
            "бюджет 5000 рублей на работу",
        ]
        ho_txt = ["возьму за 5000 рублей", "доставка 500"]
        te_txt = ["бюджет 5000 на сегодня"]

        cv = CountVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2)
        c_all = cv.fit_transform(fit_txt + ho_txt).tocsr()
        c_te = cv.transform(te_txt).tocsr()

        packed = pack_csr("m", c_all)
        reloaded = load_csr(packed, "m")
        self.assertEqual((c_all - reloaded).nnz, 0)

        xf, xh, xt = tfidf_from_counts(c_all[:len(fit_txt)], c_all[len(fit_txt):], c_te, min_df=2)

        tv = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
        rf = tv.fit_transform(fit_txt)
        rh = tv.transform(ho_txt)
        rt = tv.transform(te_txt)

        self.assertAlmostEqual(float(np.abs((xf @ xf.T - rf @ rf.T).toarray()).max()), 0.0, places=5)
        self.assertAlmostEqual(float(np.abs((xh @ xf.T - rh @ rf.T).toarray()).max()), 0.0, places=5)
        self.assertAlmostEqual(float(np.abs((xt @ xf.T - rt @ rf.T).toarray()).max()), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
