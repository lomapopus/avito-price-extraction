"""Парное сравнение прогнозов на val с 95%-ми бутстреп-интервалами."""
import argparse
import csv
from pathlib import Path

import numpy as np

from dataset import NONE, VERTICALS, read_data, score, validate

REPEATS = 5000
SEED = 42


def read_predictions(path, chats):
    validate(path, chats)
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file)
        next(rows)
        by_id = dict(rows)
    return [by_id[chat.id] for chat in chats]


def contribution(target, price):
    """Вклад одного диалога в числитель и знаменатель F1."""
    return 2 * (price == target != NONE), (price != NONE) + (target != NONE)


def compare(chats, baseline, new):
    old_scores, new_scores = score(chats, baseline), score(chats, new)
    rows = {v: [] for v in VERTICALS}
    for chat, a, b in zip(chats, baseline, new, strict=True):
        rows[chat.vertical].append(contribution(chat.target, a) + contribution(chat.target, b))

    rng = np.random.default_rng(SEED)
    estimates = {}
    deltas = {}
    for v, pairs in rows.items():
        if not pairs:
            raise ValueError(f"В val отсутствует категория {v}")
        estimates[v] = old_scores[v][-1], new_scores[v][-1]
        # Выбор с возвращением по чатам эквивалентен выбору частот одинаковых
        # пар вкладов. Так модели используют одну и ту же выборку в каждом повторе.
        values, counts = np.unique(pairs, axis=0, return_counts=True)
        draws = rng.multinomial(len(pairs), counts / len(pairs), size=REPEATS)
        totals = draws @ values
        f1 = totals[:, ::2] / np.maximum(totals[:, 1::2], 1)
        deltas[v] = f1[:, 1] - f1[:, 0]

    estimates["macro"] = np.mean(list(estimates.values()), axis=0)
    deltas["macro"] = np.mean(list(deltas.values()), axis=0)
    return {
        v: (old, new, new - old, *np.quantile(deltas[v], [0.025, 0.975]))
        for v, (old, new) in estimates.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("baseline_val", type=Path)
    parser.add_argument("new_val", type=Path)
    args = parser.parse_args()
    chats = read_data(args.data, "val")
    results = compare(chats, read_predictions(args.baseline_val, chats),
                      read_predictions(args.new_val, chats))
    print(f"Парный бутстреп по категориям, {REPEATS} повторов, seed={SEED}")
    print("Категория   Базовая    Новая     Разница   95% интервал разницы")
    for v, (old, new, delta, low, high) in results.items():
        print(f"{v:10}  {old:.6f}  {new:.6f}  {delta:+.6f}  [{low:+.6f}, {high:+.6f}]")


if __name__ == "__main__":
    main()
