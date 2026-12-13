"""Пары «возможная цена — контекст» для обучения только на услугах."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from augmentation import export_samples, synthetic_services
from dataset import NONE, read_data, training_set
from spans import extract

SEED = 42
LENGTH = 80
BASE = Path("artifacts/rubert-base")
OUT = Path("artifacts/services")
NOISE = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}|\[MASK\]")


@dataclass(frozen=True)
class Pair:
    group: int
    price: str
    left: str
    right: str
    positive: bool


def pairs(chats):
    items = []
    for group, c in enumerate(chats):
        turns = [("Продавец: " if s else "Покупатель: ") + NOISE.sub(" ", t)
                 for s, t in c.messages]
        for i, (side, text) in enumerate(c.messages):
            if side:
                continue
            for a, b in extract(text):
                price = text[a:b]
                before = " ".join(turns[:i] + ["Покупатель: " + NOISE.sub(" ", text[:a])])
                after = " ".join([NOISE.sub(" ", text[b:])] + turns[i+1:])
                items.append(Pair(group, price, before[-480:], after[:480], price == c.target))
    return items


def mine(items):
    """Трудность отрицательного кандидата оценивает SVM, не видевшая его диалог."""
    groups = [p.group for p in items]
    texts = np.array([re.sub(r"\d+", "#", p.left[-70:] + " @ " + p.right[:70])
                      for p in items], dtype=object)
    labels = np.array([p.positive for p in items])
    difficulty = np.zeros(len(items))
    folds = GroupKFold(5, shuffle=True, random_state=SEED)
    for train, held in folds.split(texts, labels, groups):
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3)
        svm = LinearSVC(dual=True, random_state=SEED)
        svm.fit(tfidf.fit_transform(texts[train]), labels[train])
        difficulty[held] = svm.decision_function(tfidf.transform(texts[held]))
    neg = np.flatnonzero(~labels)
    order = neg[np.argsort(-difficulty[neg], kind="stable")]
    count = int(labels.sum())
    selected = labels.copy()
    selected[order[:2*count]] = True
    rng = np.random.default_rng(SEED)
    selected[rng.choice(order[2*count:], count, replace=False)] = True
    return [p for p, keep in zip(items, selected) if keep]


def datasets(path):
    val = read_data(path, "val")
    train = training_set(read_data(path, "train"), val)
    real = [c for c in train if c.vertical == "Services"]
    held = [c for c in val if c.vertical == "Services"]
    synthetic = synthetic_services(real, count=800, seed=SEED)
    if {c.messages for c in synthetic} & {c.messages for c in val}:
        raise ValueError("Пересечение синтетических диалогов с val")
    export_samples(OUT / "synthetic_services.csv", synthetic)
    print("Синтетика", len(synthetic), "с ценой", sum(c.target != NONE for c in synthetic),
          "из train", sum(c.id.startswith("cf:") for c in synthetic))
    return val, held, [mine(pairs(real)), pairs(synthetic), pairs(held)]


def encode(pair, tokenizer):
    """[CLS] Цена: сумма [SEP] контекст [MASK] сумма контекст [SEP]."""
    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False, verbose=False)

    price = ids(pair.price)[:12]
    prefix = [tokenizer.cls_token_id] + ids("Цена:") + price + [tokenizer.sep_token_id]
    left, right = ids(pair.left), ids(pair.right)
    room = LENGTH - len(prefix) - len(price) - 2
    nleft = min(len(left), max(room // 2, room - len(right)))
    start = len(prefix) + nleft
    tokens = prefix + left[len(left)-nleft:] + [tokenizer.mask_token_id] + price
    tokens += right[:room-nleft] + [tokenizer.sep_token_id]
    return tokens, len(prefix), start


def verify_model():
    for line in Path("base.sha256").read_text().splitlines():
        expected, filename = line.split()
        with open(filename, "rb") as file:
            digest = sha256()
            for chunk in iter(lambda: file.read(2**20), b""):
                digest.update(chunk)
        if expected != digest.hexdigest():
            raise ValueError(f"Контрольная сумма не совпадает для {filename}")


def answers(chats, pairs, prob, threshold=.5):
    best = [(threshold, NONE)] * len(chats)
    for p, item in zip(prob, pairs, strict=True):
        if p > best[item.group][0]:
            best[item.group] = p, item.price
    return [price for _, price in best]
