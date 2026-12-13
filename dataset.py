"""Данные, проверка ответа и точная метрика Stepik."""
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

VERTICALS = ("Goods", "Transport", "Realty", "Services")
HEADER = ["chat_id", "target_price"]
NONE = "NONE"


@dataclass(frozen=True)
class Chat:
    id: str
    vertical: str
    messages: tuple[tuple[bool, str], ...]
    target: str | None = None

    def contains(self, price):
        return any(not side and price in text for side, text in self.messages)


def read_data(directory: Path, split: str) -> list[Chat]:
    path = directory / f"{split}.csv"
    print(split, "sha256", sha256(path.read_bytes()).hexdigest())
    chats = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            messages = tuple((m["side"], m["text"]) for m in json.loads(row["payload"]))
            chat = Chat(row["chat_id"], row["vertical"], messages, row.get("target"))
            if not chat.id or chat.vertical not in VERTICALS or (split != "test" and not chat.target):
                raise ValueError(f"Некорректная запись {chat.id}")
            chats.append(chat)
    return chats


def training_set(train, val):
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


def score(chats, predictions):
    counts = {v: [0, 0, 0] for v in VERTICALS}
    for chat, price in zip(chats, predictions, strict=True):
        if not chat.target or not price:
            raise ValueError("Нужны непустые прогноз и эталон")
        row = counts[chat.vertical]
        row[0] += price != NONE
        row[1] += chat.target != NONE
        row[2] += price != NONE and price == chat.target
    return {v: (p, t, c, 2*c/(p+t) if p+t else 0.0) for v, (p,t,c) in counts.items()}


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
