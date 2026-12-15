"""Границы возможных цен в исходной реплике, без оценки намерения покупателя."""

import re

# Сохраняем позиции в исходной строке, включая неразрывные пробелы.
_SPACE = r"[^\S\r\n]*"
_SKIP = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}")
_NUMBER = (
    r"\d+(?:(?:[ \xa0\u202f]|[ ]?[.,:'\u2019])\d{3}(?!\d)|[ ]?[.,][ ]000(?!\d))*"
    r"(?:[ ]?[.,'\u2019]\d{1,2}(?!\d))?"
)
_MILLION = r"(?:миллион|милион|мильон|лям|лимон)(?:а|ов)?|млн|миль?|мл|м|кк"
_THOUSAND = r"т[ыи]сяч[аиуе]?|тыщ[аиу]?|тысч?|ты[чм]|тсч|тис(?:ич)?|тыр|тч?|[кk]"
_MONEY = r"(?:руб(?:л[ьяе]|лей)?|р|рэ|доллар(?:а|ов)?|евро|дирхам(?:а|ов)?)(?!\w)|[₽$€]"
_SEP = rf"{_SPACE}(?:\.{_SPACE})?"
# У двойных сокращений вроде «т.р.» конечная точка обычно входит в разметку.
_SUFFIX = rf"""
    {_SEP}
    (?:
        (?:{_MILLION}|{_THOUSAND})\.{_SPACE}(?:р(?:уб)?\.(?!\w)|{_MONEY})
      | (?:{_MILLION}|{_THOUSAND})(?:{_SPACE}(?:{_MONEY})|(?!\w))
      | (?:{_MONEY})
    )
"""
# «1 млн 250 тысяч», «миллион 300», «тысяч за 50».
_COMPOSITE = rf"""
    (?:{_NUMBER}{_SPACE}(?:{_MILLION}|л)|\bмиллион|\bлям)
    {_SEP}{_NUMBER}
    | \b(?:тысяч[аи]?|тыс|рубля|мил)[ ]+(?:за[ ]+)?{_NUMBER}
"""
_DIGITS = re.compile(rf"(?:{_COMPOSITE}|{_NUMBER})(?:{_SUFFIX})?", re.I | re.X)

_CARDINAL = r"""
    один(?:надцать)?|одн[уао]|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять
  | десять|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать
  | семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят
  | пятьсят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста
  | четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тр[её]хсот
  | полтор[аы]|полмиллиона|полтинник|сотк[ау]|десятк[ау]|пят[её]рк[ау]|единичку
  | пару(?=[ ]+т\b)|пол[ ]+цены|двестиписят|сотен|сотни
  | тысяч[аиуе]?|тыщ[аиу]?|тыс|(?:миллион|милион|мильон|лям|лимон)(?:а|ов)?|лямон
"""
_WORDS = re.compile(
    rf"\b(?:{_CARDINAL})\b(?:[ \xa0]+(?:{_CARDINAL})\b)*(?:{_SUFFIX})?",
    re.I | re.X,
)
_RATE = re.compile(
    r"/[ ]*(?:час|мес(?:яц)?|м2|кг)\b|[ ]+в[ ]+(?:месяц|мес|сутки)\b|[ ]*\+[ ]*ку\b",
    re.I,
)
_ABBR = re.compile(r"(?:руб|тыс|млн|мил|т|р)$", re.I)
_REDUNDANT_THOUSAND = re.compile(
    rf"(\d(?:[ \xa0\u202f.,:'\u2019]?\d){{4,}}){_SPACE}(?:{_THOUSAND})\.?",
    re.I,
)


def extract(text: str) -> list[tuple[int, int]]:
    """Вернуть упорядоченные пары (начало, конец), конец не включён."""
    masked = _SKIP.sub(lambda m: '#' * len(m[0]), text)
    spans = [m.span() for m in _DIGITS.finditer(masked)]
    # Не выдавать «тысяч» как отдельную цену внутри «13 тысяч».
    cursor = 0
    words = []
    for start, end in spans:
        words.extend(m.span() for m in _WORDS.finditer(masked, cursor, start))
        cursor = end
    words.extend(m.span() for m in _WORDS.finditer(masked, cursor))
    candidates = spans + words
    for start, end in spans:
        # Разметка неоднозначна для цен за единицу и точек после сокращений.
        if unit := _RATE.match(masked, end):
            candidates.append((start, unit.end()))
        if masked.startswith(".", end) and _ABBR.search(masked[start:end]):
            candidates.append((start, end + 1))
        if m := _REDUNDANT_THOUSAND.fullmatch(masked[start:end]):
            candidates.append((start, start + m.end(1)))
        if not masked[start].isdigit():
            digits = re.search(r"\d", masked[start:end])
            candidates.append((start + digits.start(), end))
    return sorted(set(candidates))
