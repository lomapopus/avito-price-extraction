"""Признаки одного возможного ответа и его контекста в диалоге."""
import re
from dataclasses import dataclass

from dataset import VERTICALS
from spans import extract

MASK = re.compile(r"<[^>]+>|\\u[0-9a-fA-F]{4}")
OFFER = r"заб[еи]р|куплю|купить|возьм|взять|отда|отд[ае]те|продад|продат|договор|предл[оа]|готов|устроит|уступите|рассмотр|рассматр|по рукам|сойтись|сможем|давайте"
BUDGET = r"бюджет|располага|на руках|максим|предел|потолок|рассчитыв|больше нет|хватит|есть только|только есть|налич|за нал\b|карман|имеется"
EXCLUDE = r"скидк|сброс|скин|скид|торг на|доплат|обмен|доставк|пересыл|покупал|платил|выставл|объявлени|авито стоит"
REACTION = r"нет|не[ т]|мало|низк|дешев|смешно|не от|извин|отказ|последн|миним|крайн|окончат|забирай|отдам|соглас|уступ|цена|торг"
UNIT = r"^(?:шт|чел|метр|соток|кг|км|мм|см|м2|кв|дн|час|мин|сут|руб/|месяц|год|лет|дек|янв|фев|мар|апр|ма[яй]|ию[нл]|авг|сен|окт|ноя|размер|%|[:хx/])"
CURRENCY = r"руб|₽|[$€]|р\.?$|доллар|евро"
MILLION = r"мил|мл|лям|кк|м$"
THOUSAND = r"ты|[kк]|т"


def clean(text):
    return " ".join(re.sub(r"\d+", "#", MASK.sub(" ", text.lower())).split())


def amount(price):
    """Приблизительная величина для сравнений. Исходная строка остаётся неизменной."""
    num = re.search(r"\d+(?:[.,]\d+)*", re.sub(r"\s+", "", price.lower()))
    if not num:
        return 0
    pieces = re.split("[.,]", num[0])
    decimal = pieces.pop() if len(pieces) > 1 and len(pieces[-1]) < 3 else "0"
    value = float("".join(pieces) + "." + decimal)
    if re.search(MILLION, price.lower()):
        return value * 1_000_000
    if re.search(THOUSAND, price.lower()):
        return value * 1000
    return value


@dataclass
class Candidate:
    price: str
    context: str
    features: list
    dialogue: str
    extra: list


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
    results = []
    for j, (i, start, end, price) in enumerate(matches):
        before = clean(raw[i][:start])
        after = clean(raw[i][end:])
        left, right = before[-45:], after[:45]
        near = left + " @ " + right
        prev = texts[i-1] if i else ""
        following = texts[i+1] if i+1 < len(texts) else ""
        next_seller = next((texts[k] for k in range(i+1, len(texts)) if chat.messages[k][0]), "")
        prev_seller = next((texts[k] for k in range(i-1, -1, -1) if chat.messages[k][0]), "")
        context = f"^{before[-70:]}@{after[:70]}$"
        value = all_values[j]
        digits = re.sub(r"\D", "", price)
        p = price.lower()
        # Неявный масштаб («за 300» при цене 350000) встречается часто.
        ratios = [v / value for k, v in seller if value and v and k < i]
        later = [v / value for k, v in seller if value and v and k > i]
        features = [
            *(chat.vertical == v for v in VERTICALS),
            len(price), len(digits), len(digits.rstrip("0")), len(digits)-len(digits.rstrip("0")),
            digits.endswith("5"), digits.startswith("0"), value, 1950 <= value <= 2035,
            p.isdigit(), "." in p, "," in p, " " in p, "\xa0" in p,
            bool(re.search(CURRENCY,p)), bool(re.search(THOUSAND,p)), bool(re.search(MILLION,p)),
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
            bool(re.match(UNIT, right)), right.startswith("?"), "?" in right,
            bool(re.search(r"[а-яa-z]$", raw[i][:start].lower())),
            bool(re.match("[а-яa-z]",raw[i][end:].lower())),
            bool(re.search(REACTION,next_seller)), bool(re.search(r"сколько|предлаг|ваш[аи] цен|бюджет", prev_seller)),
            *(bool(re.search(pattern, txt)) for txt in (near, texts[i], prev, following)
              for pattern in (OFFER, BUDGET, EXCLUDE, r"цен|стоим|торг|стоит|дорог|дешев", r"здрав|добры|привет")),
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
        results.append(Candidate(price, context, features, dialogue, extra))
    return results
