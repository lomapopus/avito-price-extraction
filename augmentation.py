"""Детерминированные учебные примеры для услуг. Вызывать только после разбиения."""
import random
import re

from dataset import Chat, NONE
from spans import extract


def _variants(train, rng):
    """Меняем одну сумму, если в чате нет других кандидатов даже у продавца."""
    for chat in train:
        if chat.vertical != "Services" or not chat.target:
            continue
        match = re.fullmatch(r"([1-9]\d{2,5})(\s*(?:р|руб|рублей|₽)?)", chat.target, re.I)
        if not match:
            continue
        hits = [(i, a, b) for i, (_, t) in enumerate(chat.messages) for a, b in extract(t)]
        if len(hits) != 1:
            continue
        i, a, b = hits[0]
        side, text = chat.messages[i]
        if side or text[a:b] != chat.target:
            continue
        number = int(match[1])
        step = 10 ** (len(match[1]) - 2)
        if number % step:
            continue
        # Шаг кратен десяти, поэтому сохраняется согласование «рублей».
        delta = rng.choice((-1, 1)) * step
        if len(str(number + delta)) != len(match[1]):
            delta = -delta
        price = str(number + delta) + match[2]
        messages = list(chat.messages)
        messages[i] = (False, text[:a] + price + text[b:])
        yield tuple(messages), price, f"cf:{chat.id}"


def _price(amount, style):
    if amount >= 1000:
        if style == 0:
            return f"{amount:,}".replace(",", " ") + " ₽"
        if style == 1 and amount % 500 == 0:
            return f"{amount / 1000:g}к".replace(".", ",")
    return str(amount) + ("", "", "р", " руб", "₽", " рублей")[style]


def _templates(rng):
    """Один и тот же номинал в разных ролях. Третий пример — число без оферты."""
    task = rng.choice(("Нужна уборка", "Интересует видеосъемка", "Нужна настройка сети",
                       "Нужна перевозка вещей", "Ищу мастера по ремонту", "Нужен курьер"))
    greeting = rng.choice(("", "Добрый день! ", "здравствуйте ", "Привет, "))
    hour = rng.randint(8, 19)
    date = rng.randint(1, 28)
    intro = greeting + task + rng.choice(("", f" на {date} июня", f" к {hour}:00", " на выходных"))
    amount = rng.randrange(3, 35) * 500
    style = rng.randrange(6)
    low, price, high = (_price(amount + diff, style) for diff in (-500, 0, 1000))
    unit = rng.choice(("за страницу", "за снимок", "за штуку", "за метр", "за деталь"))
    rate = _price(rng.randrange(5, 65) * 10, style)
    n = rng.randrange(5, 45)
    positive, negative, target = rng.choice((
        ((intro, "Какой у вас бюджет?", price),
         (intro, "Какой у вас бюджет?", f"Пока не знаю. В прайсе {price}, это за всё?"), price),
        ((intro, f"Стоимость {high}", f"У меня всего {price}, возьмётесь?"),
         (intro, f"Стоимость {high}", f"А скидку {price} сможете сделать?"), price),
        ((f"{intro}. Если от {low} до {price} то подходит",),
         (f"{intro}. У вас цены от {low} до {price}, от чего зависит?",), price),
        ((f"{intro}. За {low} можно?", f"Минимум {high}", f"Тогда могу {price}"),
         (intro, f"Минимум {high}", f"В прошлый раз платил {price}. Надо подумать"), price),
        ((intro, "Какую сумму рассматриваете?", f"хотели уложиться в {price}"),
         (intro, "Какую сумму рассматриваете?", f"Не определились. Доставка еще {price}?"), price),
        ((f"Объём {n} шт. Могу платить {rate} {unit}, подойдёт?",),
         (f"Объём {n} шт. У вас указано {rate} {unit}, это актуально?",), rate),
        ((f"{intro}. {price} устроит?", "Не получится"),
         (f"{intro}. В другом месте насчитали {price}, у вас какой тариф?",), price),
        ((intro, f"Цена {price}", f"За {price} согласен"),
         (intro, f"Цена {price}", f"За {price} дороговато"), price),
    ))
    noise = rng.choice((
        (intro, f"Услуга обойдется в {price}", f"дорого. Можно после {hour} обсудить?"),
        (intro, "На какое время записать?", f"{hour}:30, если свободно"),
        (f"{greeting}Нужно распечатать {n} комплектов по {date} страниц, сколько будет стоить?",),
        (f"{greeting}Выезд на {n} км от города, за дорогу ещё {rate} берёте?",),
        (f"{greeting}Сколько дней займёт ремонт?", "А какой объём?", f"до {n} квадратов"),
        (f"{greeting}Есть тираж {amount} штук. До {date} числа успеете?",),
        (intro, "Укажите метраж", f"примерно {n} м², не больше"),
    ))
    for turns, answer in ((positive, target), (negative, NONE), (noise, NONE)):
        yield tuple((bool(i % 2), text) for i, text in enumerate(turns)), answer


def synthetic_services(train: list[Chat], *, count: int, seed: int) -> list[Chat]:
    """Примерно треть диалогов с ценой. Не использовать для валидации."""
    if count < 0:
        raise ValueError("count должен быть неотрицательным")
    rng = random.Random(seed)
    seen = {chat.messages for chat in train}
    samples = []

    def add(messages, target, source):
        if messages in seen or len(samples) >= count:
            return
        spans = [t[a:b] for seller, t in messages if not seller for a, b in extract(t)]
        if not spans or (target != NONE and target not in spans):
            return
        seen.add(messages)
        samples.append(Chat(f"{source}:{len(samples)}", "Services", messages, target))

    variants = list(_variants(train, rng))
    rng.shuffle(variants)
    for messages, price, source in variants[:count // 10]:
        add(messages, price, source)
    for _ in range(count * 5):
        if len(samples) == count:
            break
        for messages, target in _templates(rng):
            add(messages, target, "tpl")
    if len(samples) != count:
        raise ValueError("Не хватает уникальных примеров")
    rng.shuffle(samples)
    return samples


def export_samples(path, samples):
    """Локальный файл для проверки примеров в том же формате, что train.csv."""
    import csv
    import json
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["chat_id", "vertical", "payload", "target"])
        for c in samples:
            messages = [{"side": side, "text": text} for side, text in c.messages]
            writer.writerow([c.id, c.vertical, json.dumps(messages, ensure_ascii=False), c.target])
