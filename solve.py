"""Обучение, локальная оценка и подготовка CSV."""
import argparse
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from dataset import NONE, read_data, score, submit, training_set
from features import candidates
from selection import adjust_service

SEED = 42
THRESHOLDS = {"Goods": 0.50, "Transport": 0.35, "Realty": 0.40, "Services": 0.50}


class Batch:
    def __init__(self, chats):
        self.chats = chats
        rows = [candidates(chat) for chat in chats]
        self.group = np.repeat(np.arange(len(rows)), [len(row) for row in rows])
        self.items = [candidate for row in rows for candidate in row]
        self.x = np.asarray([c.features for c in self.items], dtype=np.float32)
        self.y = np.array([chats[g].target == c.price for g, c in zip(self.group, self.items)])
        self.extra = np.asarray([c.extra for c in self.items], dtype=np.float32)

    def best(self, prob):
        winners = [(0.0, NONE)] * len(self.chats)
        for group, item, p in zip(self.group, self.items, prob, strict=True):
            if self.chats[group].vertical == "Services":
                p = adjust_service(item, p)
            if p > winners[group][0]:
                winners[group] = (p, item.price)
        return winners


def context_scores(train, other, field):
    # Каждый обучающий пример получает прогноз модели, не видевшей этот чат.
    train_text = np.array([getattr(c, field) for c in train.items], dtype=object)
    other_text = np.array([getattr(c, field) for c in other.items], dtype=object)
    oof = np.zeros(len(train.items))
    external = np.zeros(len(other.items))
    folds = GroupKFold(5, shuffle=True, random_state=SEED)
    for fit, hold in folds.split(train_text, train.y, train.group):
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=4, sublinear_tf=True)
        x = tfidf.fit_transform(train_text[fit])
        clf = LinearSVC(C=2, dual=True, random_state=SEED)
        clf.fit(x, train.y[fit])
        oof[hold] = clf.decision_function(tfidf.transform(train_text[hold]))
        external += clf.decision_function(tfidf.transform(other_text)) / folds.n_splits
    return oof, external


def train_model(train, other):
    a, b = context_scores(train, other, "context")
    print("Локальная модель готова", flush=True)
    u, v = context_scores(train, other, "dialogue")
    print("Контекстные признаки готовы", flush=True)
    model = CatBoostClassifier(iterations=550, depth=6, learning_rate=0.07, l2_leaf_reg=3,
                               random_seed=SEED, thread_count=4, verbose=False, allow_writing_files=False)
    model.fit(np.column_stack((train.x, a)), train.y)
    local = model.predict_proba(np.column_stack((other.x, b)))[:, 1]
    model.fit(np.column_stack((train.x, train.extra, a, u)), train.y)
    full = model.predict_proba(np.column_stack((other.x, other.extra, b, v)))[:, 1]
    return np.where([other.chats[g].vertical == "Services" for g in other.group], local, full)


def predict(chats, best, thresholds):
    return [price if p >= thresholds[chat.vertical] else NONE
            for chat, (p, price) in zip(chats, best, strict=True)]


def report(chats, predictions):
    scores = score(chats, predictions)
    print("vertical P T C F1")
    for v, (p, t, c, f1) in scores.items():
        print(v, p, t, c, f"{f1:.6f}")
    print(f"macro-F1 {np.mean([s[-1] for s in scores.values()]):.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--submit", type=Path, help="Сформировать итоговый CSV по test")
    args = parser.parse_args()
    train = read_data(args.data, "train")
    val = read_data(args.data, "val")
    train = Batch(training_set(train, val))
    print(len(train.chats), "чатов для обучения,", len(train.items), "кандидатов", flush=True)
    test = read_data(args.data, "test") if args.submit else []
    # Две независимые оценки теми же обученными моделями, без подгонки на этих строках.
    other = Batch(val + test)
    probabilities = train_model(train, other)
    winners = other.best(probabilities)
    predictions = predict(other.chats, winners, THRESHOLDS)
    report(val, predictions[:len(val)])
    if args.submit:
        submit(args.submit, test, predictions[len(val):])
        print("Проверено строк", len(test))


if __name__ == "__main__":
    main()
