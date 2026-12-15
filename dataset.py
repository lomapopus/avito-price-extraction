"""Данные, проверка ответа и точная метрика Stepik."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

VERTICALS = ("Goods", "Transport", "Realty", "Services")
HEADER = ["chat_id", "target_price"]
NONE = "NONE"


@dataclass(frozen=True)
class Chat:
    id: str
    vertical: str
    messages: tuple[tuple[bool, str], ...]
    target: str | None = None

    def contains(self, price: str) -> bool:
        return any(not side and price in text for side, text in self.messages)


def sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_data(directory: Path, split: str) -> list[Chat]:
    path = directory / f"{split}.csv"
    print(split, "sha256", sha256_file(path))
    chats = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            messages = tuple((m["side"], m["text"]) for m in json.loads(row["payload"]))
            chat = Chat(row["chat_id"], row["vertical"], messages, row.get("target"))
            if not chat.id or chat.vertical not in VERTICALS or (split != "test" and not chat.target):
                raise ValueError(f"Некорректная запись {chat.id}")
            chats.append(chat)
    return chats


def training_set(train: list[Chat], val: list[Chat]) -> list[Chat]:
    held_out = {c.messages for c in val}
    held_ids = {c.id for c in val}
    groups = defaultdict(list)
    for chat in train:
        groups[chat.messages].append(chat)
    result = []
    for messages, copies in groups.items():
        if messages in held_out or any(c.id in held_ids for c in copies):
            continue
        if len({c.target for c in copies}) > 1:
            continue
        c = copies[0]
        if c.target == NONE or c.contains(c.target):
            result.append(c)
    return result


def combined_training_set(raw_train: list[Chat], raw_val: list[Chat]) -> tuple[list[Chat], np.ndarray]:
    """Объединяет очищенный train и очищенный val без дублей, конфликтов и недословных эталонов."""
    clean_tr = training_set(raw_train, raw_val)
    tr_msgs = {c.messages for c in clean_tr}
    tr_ids = {c.id for c in clean_tr}

    va_groups = defaultdict(list)
    for chat in raw_val:
        va_groups[chat.messages].append(chat)

    clean_va = []
    for messages, copies in va_groups.items():
        if messages in tr_msgs or any(c.id in tr_ids for c in copies):
            continue
        if len({c.target for c in copies}) > 1:
            continue
        c = copies[0]
        if c.target == NONE or c.contains(c.target):
            clean_va.append(c)

    chats = clean_tr + clean_va
    is_val = np.array([0] * len(clean_tr) + [1] * len(clean_va), dtype=np.int8)
    if len({c.id for c in chats}) != len(chats):
        raise ValueError("Обнаружены повторные chat_id в train+val")
    if len({c.messages for c in chats}) != len(chats):
        raise ValueError("Обнаружены повторные тексты диалогов в train+val")
    return chats, is_val


def score(chats: list[Chat], predictions: list[str]) -> dict[str, tuple[int, int, int, float]]:
    counts = {v: [0, 0, 0] for v in VERTICALS}
    for chat, price in zip(chats, predictions, strict=True):
        if not chat.target or not price:
            raise ValueError("Нужны непустые прогноз и эталон")
        row = counts[chat.vertical]
        row[0] += price != NONE
        row[1] += chat.target != NONE
        row[2] += price != NONE and price == chat.target
    return {v: (p, t, c, 2 * c / (p + t) if p + t else 0.0) for v, (p, t, c) in counts.items()}


def metrics_dict(chats: list[Chat], predictions: list[str]) -> dict:
    sc = score(chats, predictions)
    return {
        "macro": float(np.mean([s[-1] for s in sc.values()])),
        **{v: list(sc[v]) for v in VERTICALS},
    }


def format_metrics(chats: list[Chat], predictions: list[str]) -> tuple[float, str]:
    sc = score(chats, predictions)
    macro = float(np.mean([s[-1] for s in sc.values()]))
    parts = " | ".join(f"{v[:4]}={sc[v][-1]:.4f}({sc[v][2]}/{sc[v][0]})" for v in VERTICALS)
    return macro, parts


def validate(path, chats):
    lookup = {chat.id: chat for chat in chats}
    if len(lookup) != len(chats):
        raise ValueError("Повторные идентификаторы во входных данных")
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError("Неверный заголовок")
        for key, price in reader:
            chat = lookup.pop(key, None)
            if chat is None or not price or price != price.strip():
                raise ValueError(f"Некорректная строка {key}")
            if price != NONE and not chat.contains(price):
                raise ValueError(f"Фрагмента нет у покупателя {key}")
    if lookup:
        raise ValueError(f"Пропущено строк {len(lookup)}")


def submit(path, chats, predictions):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        for chat, price in zip(chats, predictions, strict=True):
            writer.writerow([chat.id, price])
    validate(path, chats)
