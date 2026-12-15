"""Признаки одного возможного ответа и его контекста в диалоге."""
import re
from dataclasses import dataclass

import numpy as np

from dataset import NONE, VERTICALS
from spans import extract

MASK = re.compile(r"<[^>]+>|\\u[0-9a-fA-F]{4}")
OFFER = r"заб[еи]р|куплю|купить|возьм|взять|отда|отд[ае]те|продад|продат|договор|предл[оа]|готов|устроит|уступите|рассмотр|рассматр|по рукам|сойтись|сможем|давайте"
BUDGET = r"бюджет|располага|на руках|максим|предел|потолок|рассчитыв|больше нет|хватит|есть только|только есть|налич|за нал\b|карман|имеется"
EXCLUDE = r"скидк|сброс|скин|скид|торг на|доплат|обмен|доставк|пересыл|покупал|платил|выставл|объявлени|авито стоит"
REACTION = r"нет|не[ т]|мало|низк|дешев|смешно|не от|извин|отказ|последн|миним|крайн|окончат|забирай|отдам|соглас|уступ|цена|торг"
UNIT = r"^(?:шт|чел|люд|метр|соток|кг|км|мм|см|м2|м²|кв|дн|час|мин|сут|руб/|месяц|год|лет|дек|янв|фев|мар|апр|ма[яй]|ию[нл]|авг|сен|окт|ноя|размер|%|град|пачек|[:хx/])"
CURRENCY = r"руб|₽|[$€]|р\.?$|доллар|евро"
MILLION = r"мил|мл|лям|кк|м$"
THOUSAND = r"ты|[kк]|т"
NEGATE_LEFT = r"(?:не готов[аы]?|не куплю|не возьму|не буду|не потяну|не подходит|не устроит|дорого|перебор|ошибся|ошиблась|вместо|а не)\W*$"
NEGATE_RIGHT = r"^(?:не готов[аы]?|не куплю|не возьму|не буду|не потяну|не подходит|не устроит|не отдам|не продам|дорого|перебор|слишком)\b"
REF_PRICE = r"в магазине|в соседнем|у других|в другом месте|на озоне|на вб|застройщик|рыночн|в объявлени|написано|указано|продают|покупал[аи]?|брал[аи]?|платил[аи]?|платит|платят|стоят|стоил[аои]?"
EXCLUDE_NEAR = r"скидк|сброс|скин|доплат|доставк|пересыл|градус|пробег|объ[её]м|пачек|карточек|рассрочк"
BUYOUT = r"на выкуп|выкуп|готов[аы]? отдать|отдам за|крайняя цена|по цене что у вас"
SPEC_CTX = r"градус|пробег|объ[её]м|двигат|мотор|пачек|карточек|слайд|рассрочк"

_WORD_VALS = {
    "один": 1, "одну": 1, "одна": 1, "одно": 1, "единичку": 1,
    "два": 2, "две": 2, "пару": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
    "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19, "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "пятьсят": 50, "шестьдесят": 60, "семьдесят": 70,
    "восемьдесят": 80, "девяносто": 90, "сто": 100, "двести": 200,
    "триста": 300, "трехсот": 300, "трёхсот": 300, "четыреста": 400,
    "пятьсот": 500, "шестьсот": 600, "семьсот": 700, "восемьсот": 800,
    "девятьсот": 900, "двестиписят": 250,
    "полтора": 1.5, "полторы": 1.5, "полмиллиона": 500_000,
    "полтинник": 50, "сотка": 100, "сотку": 100, "десятка": 10, "десятку": 10,
    "пятерка": 5, "пятёрка": 5, "пятерку": 5, "пятёрку": 5,
}
_WORD_MULT = {
    "сотен": 100, "сотни": 100,
    "тысяча": 1000, "тысячи": 1000, "тысячу": 1000, "тысяче": 1000, "тысяч": 1000,
    "тыща": 1000, "тыщи": 1000, "тыщу": 1000, "тыщ": 1000, "тыс": 1000,
    "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000,
    "милион": 1_000_000, "милиона": 1_000_000, "милионов": 1_000_000,
    "мильон": 1_000_000, "мильона": 1_000_000, "мильонов": 1_000_000,
    "лям": 1_000_000, "ляма": 1_000_000, "лямов": 1_000_000, "лямон": 1_000_000,
    "лимон": 1_000_000, "лимона": 1_000_000, "лимонов": 1_000_000,
}


def clean(text):
    return " ".join(re.sub(r"\d+", "#", MASK.sub(" ", text.lower())).split())


def _parse_num_token(tok):
    pieces = re.split(r"[.,:'\u2019]", tok)
    decimal = pieces.pop() if len(pieces) > 1 and len(pieces[-1]) < 3 else "0"
    return float("".join(pieces) + "." + decimal)


def _words_amount(low):
    tokens = re.findall(r"[а-яё]+", low)
    if not tokens:
        return 0.0
    total = 0.0
    cur = 0.0
    matched = False
    for tok in tokens:
        if tok in _WORD_VALS:
            cur += _WORD_VALS[tok]
            matched = True
        elif tok in _WORD_MULT:
            m = _WORD_MULT[tok]
            total += (cur if cur else 1.0) * m
            cur = 0.0
            matched = True
    total += cur
    if not matched:
        return 0.0
    if total < 1000 and re.search(MILLION, low) and not any(t in _WORD_MULT and _WORD_MULT[t] == 1_000_000 for t in tokens):
        return total * 1_000_000
    if total < 10_000 and re.search(r"\b(?:т\.?р\.?|тыс|к|k|т)\b", low) and not any(t in _WORD_MULT and _WORD_MULT[t] >= 1000 for t in tokens):
        return total * 1000
    return total


def amount(price):
    """Приблизительная величина для сравнений. Исходная строка остаётся неизменной."""
    low = price.lower()
    # Составные миллионы: «1 млн 250 тысяч», «2м 400», «миллион 300».
    comp = re.match(
        r"^\s*(?:(\d+(?:[ \xa0\u202f.,:'\u2019]\d+)*)\s*(?:мил\w*|млн|мл|м|лям\w*|лимон\w*|л)|(миллион|лям))\s*\.?\s*(\d+(?:[ \xa0\u202f.,:'\u2019]\d+)*)",
        low,
    )
    if comp:
        major = 1.0 if comp[2] else _parse_num_token(re.sub(r"[ \xa0\u202f]+", "", comp[1]))
        minor = _parse_num_token(re.sub(r"[ \xa0\u202f]+", "", comp[3]))
        if minor < 1000:
            minor *= 1000
        return major * 1_000_000 + minor
    compact = re.sub(r"[ \xa0\u202f]+", "", low)
    num = re.search(r"\d+(?:[.,:'\u2019]\d+)*", compact)
    if not num:
        return _words_amount(low)
    value = _parse_num_token(num[0])
    tail = low[low.find(num[0][-1]) + 1:] if num[0] else low
    if value < 1000 and re.search(MILLION, low):
        return value * 1_000_000
    if value < 10_000 and re.search(THOUSAND, tail if re.search(THOUSAND, tail) else low):
        return value * 1000
    return value


@dataclass
class Candidate:
    price: str
    context: str
    features: list
    dialogue: str
    extra: list
    norm_val: float = 0.0


def candidates(chat):
    raw = [text for _, text in chat.messages]
    texts = [clean(t) for t in raw]
    matches = [(i, a, b, text[a:b]) for i, (side, text) in enumerate(chat.messages)
               if not side for a, b in extract(text)]
    if not matches:
        return []
    all_values = [amount(p) for _, _, _, p in matches]
    seller = [(i, amount(text[a:b])) for i, (side, text) in enumerate(chat.messages)
              if side for a, b in extract(text)]

    # Предварительная классификация очевидных не-оферт и нормализация неявного масштаба.
    meta = []
    for j, (i, start, end, price) in enumerate(matches):
        before = clean(raw[i][:start])
        after = clean(raw[i][end:])
        left, right = before[-45:], after[:45]
        near = left + " @ " + right
        value = all_values[j]
        p = price.lower()
        has_cur = bool(re.search(CURRENCY, p))
        has_th = bool(re.search(THOUSAND, p))
        has_mln = bool(re.search(MILLION, p))
        is_unit = bool(re.match(UNIT, right))
        is_split = bool(re.search(r"#\s*/\s*$", left) or re.match(r"^/\s*#", right))
        is_year = 1950 <= value <= 2035 and not (has_cur or has_th or has_mln)
        is_clock = bool(
            re.match(r"^:\d", raw[i][end:])
            or re.search(r"\d:\s*$", raw[i][:start])
            or re.match(r"^(?:утра|вечера|дня|ночи|часов|час\b)", right)
        )
        is_neg = bool(re.search(NEGATE_LEFT, left[-32:]) or re.match(NEGATE_RIGHT, right[:32]))
        is_ref = bool(re.search(REF_PRICE, near))
        is_non_offer = (
            is_unit or is_split or is_year or is_clock or is_neg or is_ref
            or bool(re.search(EXCLUDE_NEAR, near))
        )
        meta.append((before, after, left, right, near, has_cur, has_th, has_mln,
                     is_unit, is_split, is_clock, is_neg, is_ref, is_non_offer))

    scale_refs = [v for _, v in seller if v >= 1000] + [
        all_values[k] for k in range(len(matches)) if not meta[k][13] and all_values[k] >= 1000
    ]
    norm_values = []
    for j, value in enumerate(all_values):
        _, _, _, _, _, has_cur, has_th, has_mln, is_unit, _, is_clock, _, _, _ = meta[j]
        nv = value
        if 0 < value < 1000 and not (has_cur or has_th or has_mln or is_unit or is_clock):
            if any(0.25 <= (value * 1000) / ref <= 4.0 for ref in scale_refs):
                nv = value * 1000
            elif value < 100 and any(0.25 <= (value * 1_000_000) / ref <= 4.0 for ref in scale_refs):
                nv = value * 1_000_000
        norm_values.append(nv)

    clean_indices = [k for k in range(len(matches)) if not meta[k][13] and norm_values[k] > 0]
    clean_vals = [norm_values[k] for k in clean_indices] if clean_indices else norm_values
    max_clean = max(clean_vals) if clean_vals else 0.0
    last_clean_idx = clean_indices[-1] if clean_indices else -1

    results = []
    for j, (i, start, end, price) in enumerate(matches):
        (before, after, left, right, near, has_cur, has_th, has_mln,
         is_unit, is_split, is_clock, is_neg, is_ref, is_non_offer) = meta[j]
        prev = texts[i-1] if i else ""
        following = texts[i+1] if i+1 < len(texts) else ""
        next_seller = next((texts[k] for k in range(i+1, len(texts)) if chat.messages[k][0]), "")
        prev_seller = next((texts[k] for k in range(i-1, -1, -1) if chat.messages[k][0]), "")
        context = f"^{before[-70:]}@{after[:70]}$"
        value = all_values[j]
        norm_val = norm_values[j]
        digits = re.sub(r"\D", "", price)
        p = price.lower()
        # Неявный масштаб («за 300» при цене 350000) встречается часто.
        ratios = [v / value for k, v in seller if value and v and k < i]
        later = [v / value for k, v in seller if value and v and k > i]
        later_retract = any(
            not chat.messages[k][0] and re.search(r"ошибся|ошиблась|перепутал|не готов|передумал", texts[k])
            for k in range(i + 1, len(texts))
        )
        msg_stripped = re.sub(r"[\s?!.,:)\-(]+", "", raw[i])
        is_standalone = msg_stripped == re.sub(r"[\s?!.,:)\-(]+", "", price)
        prev_seller_vals = [v for k, v in seller if k < i and v > 0]
        last_seller_v = prev_seller_vals[-1] if prev_seller_vals else 0.0
        seller_norm_ratio = (norm_val / last_seller_v) if (norm_val and last_seller_v) else 0.0
        msg_match_idxs = [idx_m for idx_m, (mi, *_) in enumerate(matches) if mi == i]
        features = [
            *(chat.vertical == v for v in VERTICALS),
            len(price), len(digits), len(digits.rstrip("0")), len(digits)-len(digits.rstrip("0")),
            digits.endswith("5"), digits.startswith("0"), value, 1950 <= value <= 2035,
            p.isdigit(), "." in p, "," in p, " " in p, "\xa0" in p,
            has_cur, has_th, has_mln,
            len(texts), i, len(texts)-i-1, len(matches), j, len(matches)-1-j,
            all_values.count(value), value == max(all_values), value == min(all_values),
            sum(v > value for v in all_values), sum(v < value for v in all_values),
            j > 0 and value > all_values[j-1], j+1 < len(matches) and value < all_values[j+1],
            sum(k == i for k, *_ in matches), len(seller), len(prev), len(following),
            len(before), len(after), len(texts[i]), len(prev_seller), len(next_seller),
            "#" in before, "#" in after, "#" in prev_seller, "#" in next_seller,
            bool(i and chat.messages[i-1][0]), bool(i+1 < len(raw) and chat.messages[i+1][0]),
            bool(re.search(r"\bза\s*$", left)), bool(re.search(r"\bдо\s*$", left)),
            bool(re.search(r"\b(за|до|по|дам|есть|только|максимум|хочу|даю|могу|предлагаю|можно|в районе|давайте)\W*$", left)),
            bool(re.search(r"\b(с|в|к|от|на|после|из)\W*$", left)),
            bool(re.search(r"#\s*(?:-|–|—|до|или)\s*$", left)),
            bool(re.match(r"[-–—]\s*#|^(?:или|до)\s*#",right)),
            is_unit, right.startswith("?"), "?" in right,
            bool(re.search(r"[а-яa-z]$", raw[i][:start].lower())),
            bool(re.match("[а-яa-z]",raw[i][end:].lower())),
            bool(re.search(REACTION,next_seller)), bool(re.search(r"сколько|предлаг|ваш[аи] цен|бюджет", prev_seller)),
            *(bool(re.search(pattern, txt)) for txt in (near, texts[i], prev, following)
              for pattern in (OFFER, BUDGET, EXCLUDE, r"цен|стоим|торг|стоит|дорог|дешев", r"здрав|добры|привет")),
            # Очищенные от не-оферт и нормированные по масштабу сравнения внутри чата.
            norm_val, norm_val != value, is_non_offer, is_neg, is_ref, is_split, is_clock,
            (not is_non_offer) and norm_val == max_clean and max_clean > 0,
            sum(v > norm_val for v in clean_vals),
            norm_val / max_clean if max_clean else 0.0,
            bool(re.search(BUYOUT, texts[i] + " " + prev_seller)),
            bool(re.search(SPEC_CTX, near + " " + prev_seller[-45:])),
            later_retract, j == last_clean_idx,
            is_standalone,
            bool(re.search(r"сколько|предлаг|ваш[аи] цен|бюджет|по цене|крайн|какую сумму|готов[аы]? заплатить|рассчитыва|минимум|за сколько", prev_seller)),
            bool(re.search(r"в райне|нр более|не боле|около|примерно|\+-|±|уложи|хватит", left[-28:] + " " + right[:28])),
            bool(re.search(r"за слайд|за час|за сутки|в сутки|ха сутки|в месяц|за метр|за штуку|за кв|за человек", near)),
            len(clean_indices) == 1 and j == clean_indices[0],
            has_cur or has_th or has_mln,
            0.4 <= seller_norm_ratio <= 1.15,
            j == msg_match_idxs[-1],
        ]
        for rel in (ratios, later):
            features.extend([1 in rel, any(1 < x < 2 for x in rel), any(.5 < x < 1 for x in rel),
                             any(1 <= x*1000 <= 2 or 1000 <= x <= 2000 for x in rel)])
        # Отдельно учитываем контекст непосредственно у суммы и типовые анкеты.
        close = left[-24:] + " @ " + right[:24]
        cues = [
            r"бюджет|располага|уложи|рассчиты|расчиты|рассчита|потолок|максимум|пределах|не более|не больше|дороже|на руках|только есть",
            r"договор|договорил|соглас|предлож|готов|выкуп|отда|отдат|забер|забир|куплю|давай|возьм|продад|сойдем",
            r"сколько|стоит|стоимость|почем|почём|цена|цену|за сколько|скок",
            r"лет|года|людей|человек|штук|час|дата|дней|метр|сотк|минут|площад|этаж|размер|длина|ширина|суток|квартир|комнат",
            r"продал|купил|взял|брал|стоил|видел|нашел|нашёл|покупал|предлагают|других|продают|продается",
            r"сбав|скид|скин|сброс|уступк|сниз|подвин|доплат|обмен|бартер",
        ]
        extra = [
            *(bool(re.search(cue, fragment)) for cue in cues for fragment in
              (close, prev_seller, next_seller, prev + " " + following)),
            bool(re.search(r"бюджет на услугу до: *$", left)),
            bool(re.search(r"бюджет на услугу от: *$", left)),
            bool(re.search(r"\b(за|до|по|дам|даю|есть|сумма|бюджет|хотел|хотела|край|максимум|примерно|около|районе)\W*$", left)),
            bool(re.search(r"^(?:тыс|руб|к |₽|т\b|р\b|млн)",right)),
            bool(re.search(r"\b(за|до|по)\s*#\s*[-–—]$", left)),
            bool(re.search(r"(?:[.,:/хx]|\bот) *$",left)), p.endswith("."),
            bool(re.search(r"^([.,:/хx]|-|–) *#",right)),
            sum(t.count("<IMAGE>") for t in raw),
            len([v for v in all_values if v>=100]), len([v for v in all_values if v>=1000]),
            sum(len(t) for t in texts),
        ]
        dialogue = f"{prev_seller[-75:]} | {prev[-55:]} > {context} < {following[:55]} | {next_seller[:75]}"
        results.append(Candidate(price, context, features, dialogue, extra, float(norm_val)))
    return results


class Batch:
    """Матричное представление всех кандидатов списка чатов."""

    def __init__(self, chats):
        self.chats = chats
        rows = [candidates(chat) for chat in chats]
        self.group = np.repeat(np.arange(len(rows)), [len(row) for row in rows])
        self.items = [candidate for row in rows for candidate in row]
        self.x = np.asarray([c.features for c in self.items], dtype=np.float32)
        self.y = np.array([chats[g].target == c.price for g, c in zip(self.group, self.items)])
        self.extra = np.asarray([c.extra for c in self.items], dtype=np.float32)
        self.norm_val = np.asarray([c.norm_val for c in self.items], dtype=np.float32)


def best_per_chat(batch, prob: np.ndarray) -> list[tuple[float, str]]:
    """Выбирает кандидата с максимальной вероятностью в каждом чате (без ручных правил)."""
    winners = [(0.0, NONE)] * len(batch.chats)
    for g, item, p in zip(batch.group, batch.items, prob, strict=True):
        pf = float(p)
        if pf > winners[g][0]:
            winners[g] = (pf, item.price)
    return winners


def predict_chats(batch, prob: np.ndarray, threshold: float = 0.50) -> list[str]:
    """Итоговый прогноз чата при едином пороге (по умолчанию 0.50)."""
    return [price if p >= threshold else NONE for p, price in best_per_chat(batch, prob)]
