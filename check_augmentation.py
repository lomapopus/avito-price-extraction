"""Независимая проверка синтетики на пяти частях реального train для Services."""
import argparse
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedGroupKFold

from augmentation import synthetic_services
from dataset import NONE, read_data, score, submit, training_set
from service_pairs import OUT, SEED
from solve import Batch, THRESHOLDS, predict


def splits(chats):
    labels = [c.target != NONE for c in chats]
    groups = [c.id for c in chats]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fit, held in splitter.split(groups, labels, groups):
        train = [chats[i] for i in fit]
        valid = [chats[i] for i in held]
        synthetic = synthetic_services(train, count=800, seed=SEED)
        if {c.messages for c in synthetic} & {c.messages for c in valid}:
            raise ValueError("Пересечение синтетики с отложенной частью")
        yield train, synthetic, valid


def fit_predict(train, synthetic, valid):
    # Обе группы используют одинаковые числовые признаки и гиперпараметры.
    model = CatBoostClassifier(iterations=300, depth=6, learning_rate=.07, random_seed=SEED,
                               thread_count=3, verbose=False, allow_writing_files=False)
    x = np.concatenate((train.x, synthetic.x)) if synthetic is not None else train.x
    y = np.concatenate((train.y, synthetic.y)) if synthetic is not None else train.y
    model.fit(x, y)
    winners = valid.best(model.predict_proba(valid.x)[:, 1])
    return predict(valid.chats, winners, THRESHOLDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    cleaned = training_set(read_data(args.data, "train"), read_data(args.data, "val"))
    chats = [c for c in cleaned if c.vertical == "Services"]
    actual = []
    results = {0: [], 200: [], 800: []}
    for fold, (train, synthetic, valid) in enumerate(splits(chats), 1):
        a, v = Batch(train), Batch(valid)
        actual.extend(valid)
        for count, predictions in results.items():
            b = Batch(synthetic[:count]) if count else None
            pred = fit_predict(a, b, v)
            predictions.extend(pred)
            print(fold, count, score(valid, pred)["Services"])
    if len(actual) != len(chats) or set(actual) != set(chats):
        raise ValueError("Нарушена полнота разбиений")
    OUT.mkdir(parents=True, exist_ok=True)
    for count, pred in results.items():
        print(count, score(actual, pred)["Services"])
        submit(OUT / f"catboost_{count}_oof.csv", actual, pred)


if __name__ == "__main__":
    main()
