"""Проверка демо, разделения выборок и совместимости файлов эксперимента."""
import csv
import io
import json
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from dataset import NONE, VERTICALS, read_data, validate
from demo import demo
from models import CLEAN_5
from pipeline import (
    TRAIN_INPUTS, _load_results_zip, _prediction_matrix, _training_meta,
    cmd_eval, cmd_prepare, cmd_train,
)


class ReproductionTests(unittest.TestCase):
    def test_cpu_demo(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(demo(), ["7 500 ₽", NONE, "8 300 ₽", NONE])

    def test_invalid_predictions(self):
        arrays = {f"test_{m}" + ("" if m == "hgb" else "_last"): np.zeros(2) for m in CLEAN_5}
        for values in ([1], [1, np.nan], [1, -0.5], [0, 1.5], [[1], [0]]):
            arrays["test_hgb"] = np.array(values)
            with self.assertRaisesRegex(ValueError, "test_hgb"):
                _prediction_matrix(arrays, "test", 2)
        del arrays["test_hgb"]
        with self.assertRaisesRegex(ValueError, "test_hgb"):
            _prediction_matrix(arrays, "test", 2)

    def test_training_cache_mismatch(self):
        with TemporaryDirectory() as temp, chdir(temp):
            for name in TRAIN_INPUTS:
                Path(name).write_bytes(b"fixture")
            self.assertEqual(_training_meta(), _training_meta())
            Path(TRAIN_INPUTS[0]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "другого запуска"):
                _training_meta()

    @staticmethod
    def write_split(split, start, n):
        with Path(f"{split}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["chat_id", "vertical", "payload", "target"])
            for i in range(start, start + n):
                amount = str(10000 + i)
                offer = i % 2 == 0
                text = ("Возьму за " if offer else "Стоимость доставки ") + amount
                writer.writerow([i, VERTICALS[(i // 2) % 4],
                                 json.dumps([{"side": False, "text": text}]), amount if offer else NONE])

    def test_validation_roundtrip_without_test_csv(self):
        # Имитируем только тяжёлые токенизаторы и прогнозы первого уровня.
        # Упаковка, разбиение, сборка метамодели и проверка CSV настоящие.
        with TemporaryDirectory() as temp, chdir(temp), redirect_stdout(io.StringIO()):
            self.write_split("train", 0, 80)
            self.write_split("val", 80, 8)
            root = Path(".")
            with (
                patch("pipeline._build_fullchat_payload", return_value={}),
                patch("pipeline._build_cross_enc_payload", return_value={}) as pairs,
            ):
                cmd_prepare(root, root, validation=True)
            self.assertTrue(all(c.target is None for c in pairs.call_args.args[2]))
            manifest = json.loads(Path("manifest.json").read_text())
            self.assertEqual(set(manifest["csv_sha"]), {"train", "val"})
            self.assertEqual(manifest["n_train_chats"], 80)
            self.assertEqual(manifest["n_val_chats"], 0)
            Path("out").mkdir()
            _training_meta()
            for model in CLEAN_5:
                suffix = model if model == "hgb" else model + "_last"
                for split, n in (("oof", 80), ("test", 8)):
                    np.save(f"out/{split}_{suffix}.npy", np.tile([0.85, 0.1], n // 2))
            cmd_train("l2")
            results = Path("results.zip")
            with ZipFile(results) as z:
                self.assertIn("chatsm_clean_5_last_test.npy", z.namelist())
            with self.assertRaisesRegex(ValueError, "уберите|Уберите"):
                cmd_eval(root, root, results, Path("answer.csv"), None)
            cmd_eval(root, root, results, None, None)
            validate(Path("val_predictions.csv"), read_data(root, "val"))
            self.assertFalse(Path("answer.csv").exists())
            report = json.loads(Path("report_simple.json").read_text())
            self.assertEqual(report["strict_holdout"]["val_050"]["macro"], 1.0)
            self.assertIsNone(report["oof_val_slice"])
            with self.assertRaisesRegex(ValueError, "Код обучения"):
                _load_results_zip(results, dict(manifest, code_sha={}))
            Path("val.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "val.csv"):
                cmd_eval(root, root, results, None, None)
