"""Детерминированные реальные аугментации чатов без утечек между фолдами."""
from __future__ import annotations

import random
import re

import numpy as np

from dataset import Chat, NONE
from features import amount
from spans import extract

AUG_SPEC = (
    ("Services", 500, 500),
    ("Goods", 800, 400),
    ("Realty", 600, 300),
    ("Transport", 600, 300),
)
AUG_WEIGHT = 0.5

_INT_PRICE = re.compile(
    r"^([1-9]\d{0,2}(?:[ \xa0.]\d{3})+|[1-9]\d{1,6})(\s*(?:р\.?|руб\.?|рублей|рубля|₽|к|k|тыс\.?|т\.?р\.?|т))?$",
    re.I,
)


def parent_id(chat: Chat) -> str:
    """Исходный chat_id для группировки оригинала и аугментированных копий в один фолд."""
    if chat.id.startswith("real:"):
        parts = chat.id.split(":")
        if len(parts) >= 2:
            return parts[1]
    return chat.id


def _format_price_like(num: int, raw_num: str, suffix: str, change_style: bool, rng: random.Random) -> str:
    if not change_style:
        if " " in raw_num:
            num_str = f"{num:,}".replace(",", " ")
        elif "\xa0" in raw_num:
            num_str = f"{num:,}".replace(",", "\xa0")
        elif "." in raw_num and len(raw_num.split(".")[-1]) == 3:
            num_str = f"{num:,}".replace(",", ".")
        else:
            num_str = str(num)
        return num_str + (suffix or "")

    suf_low = (suffix or "").strip().lower()
    if re.fullmatch(r"(?:к|k|тыс\.?|т\.?р\.?|т)", suf_low):
        return rng.choice((
            f"{num}к", f"{num} тыс", f"{num} т.р.",
            f"{num * 1000:,}".replace(",", " "), f"{num * 1000} руб", str(num),
        ))
    if 1000 <= num <= 999_000 and num % 1000 == 0:
        k = num // 1000
        return rng.choice((
            f"{num:,}".replace(",", " "), f"{num:,}".replace(",", " ") + " ₽",
            f"{num} руб", f"{num}р", f"{k}к", f"{k} тыс", str(num),
        ))
    if num >= 1000:
        return rng.choice((
            f"{num:,}".replace(",", " "), f"{num:,}".replace(",", " ") + " ₽",
            f"{num} руб", f"{num}р", str(num),
        ))
    return rng.choice((str(num), f"{num}р", f"{num} руб", f"{num} ₽"))


def _replace_buyer_target(chat: Chat, new_price: str):
    """Заменяет все неперекрывающиеся точные вхождения chat.target в репликах покупателя."""
    if new_price == chat.target:
        return None
    new_msgs = []
    replaced = 0
    for side, text in chat.messages:
        if side:
            new_msgs.append((side, text))
            continue
        target_spans = [(a, b) for a, b in extract(text) if text[a:b] == chat.target]
        if not target_spans:
            new_msgs.append((side, text))
            continue
        non_ov = []
        last_end = -1
        for a, b in target_spans:
            if a >= last_end:
                non_ov.append((a, b))
                last_end = b
        parts = []
        cur = 0
        for a, b in non_ov:
            parts.append(text[cur:a])
            parts.append(new_price)
            cur = b
            replaced += 1
        parts.append(text[cur:])
        nt = "".join(parts)
        if new_price not in [nt[a:b] for a, b in extract(nt)]:
            return None
        new_msgs.append((False, nt))
    return tuple(new_msgs) if replaced else None


def _real_price_variants(train: list[Chat], rng: random.Random):
    """Безопасный сдвиг цены вверх и смена формата записи на реальных позитивных чатах."""
    for chat in train:
        if not chat.target or chat.target == NONE:
            continue
        m = _INT_PRICE.fullmatch(chat.target)
        if not m:
            continue
        raw_num, suffix = m[1], m[2] or ""
        num = int(re.sub(r"[ \xa0.]", "", raw_num))
        if num < 10:
            continue
        if num >= 100_000:
            step = 10_000 if num % 10_000 == 0 else 5_000
        elif num >= 10_000:
            step = 1_000 if num % 1_000 == 0 else 500
        elif num >= 1_000:
            step = 500 if num % 500 == 0 else 100
        elif num >= 100:
            step = 50 if num % 50 == 0 else 10
        else:
            step = 5 if num % 5 == 0 else 1
        new_num = num + rng.choice((1, 2, 3)) * step
        new_price = _format_price_like(new_num, raw_num, suffix, rng.random() < 0.5, rng)
        messages = _replace_buyer_target(chat, new_price)
        if messages is not None:
            yield chat.id, chat.vertical, messages, new_price, "price"


def _real_crop_variants(train: list[Chat], rng: random.Random):
    """Обрезка длинных чатов с сохранением всех реплик со спанами и их ближайшего контекста."""
    for chat in train:
        if not chat.target or chat.target == NONE or len(chat.messages) < 6:
            continue
        keep = set()
        for i, (side, text) in enumerate(chat.messages):
            if not side and extract(text):
                keep.add(i)
                if i > 0:
                    keep.add(i - 1)
                if i + 1 < len(chat.messages):
                    keep.add(i + 1)
        if not keep:
            continue
        if rng.random() < 0.5:
            keep.add(0)
        new_msgs = tuple(chat.messages[i] for i in sorted(keep))
        if len(new_msgs) < len(chat.messages):
            yield chat.id, chat.vertical, new_msgs, chat.target, "crop"


def _real_distractor_variants(train: list[Chat], rng: random.Random):
    """Добавление правдоподобного не-ценового числа больше target в реальный позитивный чат."""
    for chat in train:
        if not chat.target or chat.target == NONE:
            continue
        val = amount(chat.target)
        if val <= 0:
            continue
        hour = rng.randint(10, 21)
        year = rng.randint(2012, 2025)
        area = rng.randint(35, 180)
        big_ref = int(val * rng.uniform(1.2, 1.8))
        if big_ref >= 1000:
            big_ref = (big_ref // 100) * 100
        elif big_ref >= 100:
            big_ref = (big_ref // 10) * 10
        else:
            big_ref = max(int(val) + 5, 25)
        if str(big_ref) == chat.target:
            continue

        if chat.vertical == "Services":
            distractor = rng.choice((
                f"Машина {year} года, пробег {rng.randint(110, 290)} тыс км",
                f"Площадь примерно {area} м², нужно на {rng.randint(2, 5)} часа",
                f"Удобно завтра к {hour}:00, напишите если свободно",
                f"В другом месте насчитали {big_ref}, ищу подешевле",
                f"Нас будет {rng.randint(8, 25)} человек, дата {rng.randint(10, 28)} числа",
            ))
        elif chat.vertical == "Goods":
            distractor = rng.choice((
                f"В магазине новый стоит {big_ref}, поэтому ищу дешевле",
                f"Могу подъехать завтра к {hour}:00",
                f"В соседнем объявлении такой же за {big_ref} висит",
                f"Он {year} года выпуска?",
            ))
        elif chat.vertical == "Transport":
            distractor = rng.choice((
                f"Подскажите, авто {year} года? Пробег {rng.randint(120, 320)} тыс?",
                f"Могу приехать посмотреть к {hour}:00",
                f"Просто на авито похожие за {big_ref} стоят",
            ))
        else:
            distractor = rng.choice((
                f"Площадь {area} кв м, дом {year} года?",
                f"Можно посмотреть завтра к {hour}:00?",
                f"Застройщик похожую за {big_ref} продаёт",
            ))
        new_msgs = (chat.messages + ((False, distractor),) if rng.random() < 0.5
                    else ((False, distractor),) + chat.messages)
        yield chat.id, chat.vertical, new_msgs, chat.target, "dist"


def _real_hard_negatives(train: list[Chat], rng: random.Random):
    """Пертурбация чисел в реальных сложных отрицательных чатах (target == NONE)."""
    for chat in train:
        if chat.target != NONE:
            continue
        hits = [(i, a, b, text[a:b]) for i, (s, text) in enumerate(chat.messages)
                if not s for a, b in extract(text)]
        if not hits:
            continue
        new_msgs = list(chat.messages)
        for i, a, b, sp in hits:
            m = _INT_PRICE.fullmatch(sp)
            if not m:
                continue
            raw_num, suffix = m[1], m[2] or ""
            num = int(re.sub(r"[ \xa0.]", "", raw_num))
            if num < 10 or (1950 <= num <= 2030 and not suffix):
                continue
            step = 100 if num >= 1000 else (10 if num >= 100 else 2)
            new_num = num + rng.choice((-1, 1)) * step
            if new_num <= 0:
                continue
            new_sp = _format_price_like(new_num, raw_num, suffix, False, rng)
            side, text = new_msgs[i]
            new_msgs[i] = (side, text[:a] + new_sp + text[b:])
            yield chat.id, chat.vertical, tuple(new_msgs), NONE, "neg"
            break


def augment_chats(
    train: list[Chat],
    *,
    pos_count: int = 0,
    neg_count: int = 0,
    seed: int = 42,
    verticals: set[str] | None = None,
) -> list[Chat]:
    """Аугментация только на основе реальных чатов train (без шаблонов)."""
    if pos_count < 0 or neg_count < 0:
        raise ValueError("pos_count и neg_count должны быть неотрицательными")
    rng = random.Random(seed)
    source = [c for c in train if verticals is None or c.vertical in verticals]
    seen = {c.messages for c in train}

    def collect(pool, limit):
        items = list(pool)
        rng.shuffle(items)
        chosen = []
        for orig_id, vertical, messages, target, kind in items:
            if len(chosen) >= limit:
                break
            if messages in seen:
                continue
            spans = [t[a:b] for seller, t in messages if not seller for a, b in extract(t)]
            if not spans or (target != NONE and target not in spans):
                continue
            seen.add(messages)
            chosen.append(Chat(f"real:{orig_id}:{kind}:{len(chosen)}", vertical, messages, target))
        return chosen

    pos_pool = []
    if pos_count:
        pos_pool.extend(_real_price_variants(source, rng))
        pos_pool.extend(_real_crop_variants(source, rng))
        pos_pool.extend(_real_distractor_variants(source, rng))
    pos = collect(pos_pool, pos_count) if pos_count else []
    neg = collect(_real_hard_negatives(source, rng), neg_count) if neg_count else []
    result = pos + neg
    rng.shuffle(result)
    return result


def make_aug_all(chats: list[Chat], seed: int) -> list[Chat]:
    """Генерирует сбалансированный набор реальных аугментаций по вертикалям."""
    out: list[Chat] = []
    for i, (v, pc, nc) in enumerate(AUG_SPEC):
        out.extend(augment_chats(chats, pos_count=pc, neg_count=nc, seed=seed + i, verticals={v}))
    return out


def build_aug_allow(
    chats: list[Chat],
    chat_folds: np.ndarray,
    seed: int,
    blocked_msgs: set | None = None,
):
    """Генерирует реальные аугментации и битовую маску допуска по фолдам без утечек."""
    n_folds = int(chat_folds.max()) + 1
    ho_msgs = [{chats[i].messages for i in np.flatnonzero(chat_folds == f)} for f in range(n_folds)]
    id_to_idx = {c.id: i for i, c in enumerate(chats)}
    raw_aug = make_aug_all(chats, seed=seed)
    aug = [c for c in raw_aug if blocked_msgs is None or c.messages not in blocked_msgs]

    all_chats = chats + aug
    parent_idx = [i for i in range(len(chats))] + [id_to_idx[parent_id(c)] for c in aug]
    all_folds = [int(chat_folds[p]) for p in parent_idx]
    is_orig = [1] * len(chats) + [0] * len(aug)
    allow_masks = []
    for i, c in enumerate(all_chats):
        fp = all_folds[i]
        bits = 0
        for f in range(n_folds):
            if f == fp:
                continue
            if i < len(chats) or c.messages not in ho_msgs[f]:
                bits |= 1 << f
        allow_masks.append(bits)
    return all_chats, parent_idx, all_folds, is_orig, allow_masks
