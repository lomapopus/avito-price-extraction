"""Демонстрация табличной ветки на вымышленных диалогах, без загрузки данных и весов."""
from __future__ import annotations

import os

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from dataset import Chat, NONE, VERTICALS
from features import Batch, predict_chats
from tabular import SEED, build_tabular_payload, train_hgb_oof


def training_examples():
    chats = []
    for i in range(120):
        price = f"{3100 + 50 * i} ₽"
        v = VERTICALS[i % len(VERTICALS)]
        offer = ("Могу предложить", "Мой бюджет до", "Готов заплатить")[i % 3]
        other = ("Доставка стоит", "А скидка будет", "Пересылка за")[i % 3]
        chats.append(Chat(f"p{i}", v, ((False, f"{offer} {price}"),), price))
        chats.append(Chat(f"n{i}", v, ((False, f"{other} {price}?"),), NONE))
    return chats


EXAMPLES = [
    Chat("a", "Goods", ((True, "Отдам за 9 000 ₽"), (False, "Доставка стоит 400 ₽?"), (False, "Могу предложить 7 500 ₽"))),
    Chat("b", "Services", ((False, "Доставка стоит 500 ₽?"),)),
    Chat("c", "Transport", ((False, "Мой бюджет до 8 300 ₽"), (True, "Только за 10 000 ₽"))),
    Chat("d", "Realty", ((True, "Цена 50 000 ₽"), (False, "Можно посмотреть?"))),
]


def demo():
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    chats = training_examples()
    groups = [c.id for c in chats]
    folds = np.full(len(chats), -1, dtype=np.int32)
    split = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for f, (_, hold) in enumerate(split.split(groups, [c.target != NONE for c in chats], groups)):
        folds[hold] = f

    print("Учебный пример · HGB и TF-IDF · вымышленные диалоги")
    data = build_tabular_payload(chats, folds, EXAMPLES, {c.messages for c in EXAMPLES})
    with threadpool_limits(limits=1):
        _, scores = train_hgb_oof(data)
    batch = Batch(EXAMPLES)
    answers = predict_chats(batch, scores)
    for i, chat in enumerate(EXAMPLES):
        print(f"\n{chat.vertical}")
        for seller, text in chat.messages:
            print("  Продавец" if seller else "  Покупатель", "→", text)
        for k in np.flatnonzero(batch.group == i):
            price = batch.items[k].price
            print(f"  Кандидат «{price}» · оценка {scores[k]:.3f}")
        print("  Ответ →", answers[i])
    return answers


if __name__ == "__main__":
    demo()
