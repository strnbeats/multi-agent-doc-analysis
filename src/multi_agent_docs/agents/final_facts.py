"""Локальная нормализация. Оригинальные строки сохраняются для ссылок и правок."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, localcontext

_MONTHS = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)
_DATE = re.compile(
    r"\b(?:(\d{4})-(\d{1,2})-(\d{1,2})|(\d{1,2})[./](\d{1,2})[./](\d{4})|"
    r"(\d{1,2}) (" + "|".join(_MONTHS) + r") (\d{4}))\b(?: (?:года|г\.)(?!\w))?"
)
_TIME = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b")
_QUARTER = re.compile(
    r"\b(перв(?:ом|ый|ого)|втор(?:ом|ой|ого)|трет(?:ьем|ий|ьего)|четверт(?:ом|ый|ого)|"
    r"iv|iii|ii|i|[1-4](?:-й|-м)?) квартал(?:е|а)?\b"
)
_UNITS = (
    (r"процентн\w* пункт\w*|п\. ?п\.", "pp", 1),
    (r"процент(?:а|ов)?|%", "pct", 1),
    (r"промилле|‰", "pct", "0.1"),
    (r"км ?/ ?ч|километр(?:а|ов)? в час", "kmh", 1),
    (r"м ?/ ?с|метр(?:а|ов)? в секунду", "kmh", "3.6"),
    (r"км[²2]|квадратн\w* километр\w*", "sqm", 1000000),
    (r"га|гектар(?:а|ов)?", "sqm", 10000),
    (r"м[²2]|кв\. ?м|квадратн\w* метр\w*", "sqm", 1),
    (r"см[²2]|квадратн\w* сантиметр\w*", "sqm", "0.0001"),
    (r"мм[²2]|квадратн\w* миллиметр\w*", "sqm", "0.000001"),
    (r"м[³3]|куб\. ?м|кубическ\w* метр\w*", "ml", 1000000),
    (r"см[³3]|кубическ\w* сантиметр\w*", "ml", 1),
    (r"километр(?:а|ов)?|км", "m", 1000),
    (r"метр(?:а|ов)?|м", "m", 1),
    (r"сантиметр(?:а|ов)?|см", "m", "0.01"),
    (r"миллиметр(?:а|ов)?|мм", "m", "0.001"),
    (r"тонн(?:а|ы|у)?|т", "g", 1000000),
    (r"килограмм(?:а|ов)?|кг", "g", 1000),
    (r"грамм(?:а|ов)?|г", "g", 1),
    (r"миллиграмм(?:а|ов)?|мг", "g", "0.001"),
    (r"литр(?:а|ов)?|л", "ml", 1000),
    (r"миллилитр(?:а|ов)?|мл", "ml", 1),
    (r"недел(?:я|ю|и|ь)", "s", 604800),
    (r"сутки|суток|день|дня|дней", "s", 86400),
    (r"час(?:а|ов)?|ч", "s", 3600),
    (r"минут(?:а|ы|у)?|мин", "s", 60),
    (r"секунд(?:а|ы|у)?|сек|с(?! [а-я\d])", "s", 1),
    (r"мс|миллисекунд[аыу]?", "s", "0.001"),
    (r"рубл(?:ь|я|ей)|руб\.?|₽|rub", "rub", 1),
    (r"доллар(?:а|ов)?|usd|\$", "usd", 1),
    (r"евро|eur|€", "eur", 1),
)
_SCALE = r"тыс\.?|тысяч[аиу]?|млн|миллион(?:а|ов)?|млрд|миллиард(?:а|ов)?|трлн|триллион(?:а|ов)?"
_UNIT = "|".join(pattern for pattern, _, _ in _UNITS)
_FACTORS = [(re.compile(pattern), name, Decimal(factor)) for pattern, name, factor in _UNITS]
_NUMBER = r"[+-]?\d+(?: \d{3})*(?:[.,]\d+)?"
_VALUE = re.compile(rf"(?<!\w)({_NUMBER})(?: ?({_SCALE})(?!\w))?(?: ?({_UNIT})(?!\w))?")
_RANGE = re.compile(
    rf"(?<!\w)(?:от )?({_NUMBER}) до ({_NUMBER})( ?(?:{_SCALE})(?!\w))?( ?(?:{_UNIT})(?!\w))?"
)
_SUFFIX = re.compile(
    r"(иями|ами|ями|ого|его|ому|ему|ыми|ими|ов|ев|ам|ям|ах|ях|ом|ем|ой|ий|ый|ая|ые|ие|ую|а|я|ы|и|е|у|ю|ь|о)$"
)


def stem(word: str) -> str:
    if len(word) < 5:
        return word
    root = _SUFFIX.sub("", word)
    return root if len(root) >= 4 else word


def _date(match):
    year, month, day, d, m, y, day_name, name, year_name = match.groups()
    if name:
        d, m, y = day_name, _MONTHS.index(name) + 1, year_name
    try:
        value = date(int(year or y), int(month or m), int(day or d))
    except ValueError:
        return "invaliddate" + "".join(re.findall(r"\d+", match[0]))
    return f"date{value.year:04d}{value.month:02d}{value.day:02d}"


def _time(match):
    h, m, s = (int(x or 0) for x in match.groups())
    prefix = "time" if h < 24 and m < 60 and s < 60 else "invalidtime"
    return f"{prefix}{h:02d}{m:02d}" + (f"{s:02d}" if match[3] else "")


def _quarter(match):
    word = match[1]
    for i, roman in enumerate(("i", "ii", "iii", "iv"), 1):
        if word == roman or word.startswith((str(i), ("пер", "вто", "тре", "чет")[i - 1])):
            return f"quarter{i}"
    return match[0]


def _scale(word):
    if word.startswith("тыс"):
        return 10**3
    if word.startswith(("млрд", "миллиард")):
        return 10**9
    return 10**12 if word.startswith("тр") else 10**6


def _quantity(match):
    raw, scale, unit = match.groups()
    if len(raw) > 80:
        return match[0]
    with localcontext() as ctx:
        ctx.prec = len(raw) + 32
        value = Decimal(raw.replace(" ", "").replace(",", "."))
        if scale:
            value *= _scale(scale)
        label = ""
        if unit:
            for pattern, name, factor in _FACTORS:
                if pattern.fullmatch(unit):
                    label = name
                    value *= factor
                    break
        return format(value.normalize(), "f") + label


_WORDS = dict(
    enumerate(
        [
            "ноль",
            "один",
            "два",
            "три",
            "четыре",
            "пять",
            "шесть",
            "семь",
            "восемь",
            "девять",
            "десять",
            "одиннадцать",
            "двенадцать",
            "тринадцать",
            "четырнадцать",
            "пятнадцать",
            "шестнадцать",
            "семнадцать",
            "восемнадцать",
            "девятнадцать",
        ]
    )
)
_SPOKEN = {word: n for n, word in _WORDS.items()}
for step, start, names in (
    (10, 2, "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто"),
    (100, 1, "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот"),
):
    _SPOKEN.update({word: i * step for i, word in enumerate(names.split(), start)})
_SPOKEN.update(
    {
        "одна": 1,
        "одно": 1,
        "одну": 1,
        "двух": 2,
        "две": 2,
        "двое": 2,
        "трое": 3,
        "трех": 3,
        "четырех": 4,
        "пяти": 5,
        "шести": 6,
        "семи": 7,
        "восьми": 8,
        "девяти": 9,
        "десяти": 10,
        "двадцати": 20,
        "тридцати": 30,
        "сорока": 40,
        "ста": 100,
    }
)
_WORD = "|".join(_SPOKEN)
_CARDINAL = re.compile(rf"\b(?:минус )?(?:{_WORD})\b(?: (?:{_WORD}|{_SCALE})\b)*")


def _number_words(match):
    words = match[0].split()
    negative = words[0] == "минус"
    total = group = 0
    last_scale = 10**15
    previous = 1000
    for word in words[int(negative) :]:
        if word in _SPOKEN:
            n = _SPOKEN[word]
            if n >= previous or previous < 20 or previous < 100 and n >= 10:
                return match[0]
            group += n
            previous = n
        else:
            scale = _scale(word)
            if not group or scale >= last_scale:
                return match[0]
            total += group * scale
            last_scale, group, previous = scale, 0, 1000
    return str((-1 if negative else 1) * (total + group))


def canonical(text: str) -> str:
    text = " ".join(text.casefold().replace("ё", "е").replace("−", "-").split())
    text = re.sub(r"\b(?:полчаса|полчас)\b", "30 минут", text)
    text = re.sub(r"\bполсуток\b", "12 часов", text)
    text = re.sub(r"\b(?:через|спустя) (неделю|час|сутки|минуту)\b", r"через 1 \1", text)
    text = re.sub(r"\bкажд(?:ый|ую|ые) (неделю|час|сутки|минуту)\b", r"каждые 1 \1", text)
    text = re.sub(r"\bежечасно\b", "каждые 1 час", text)
    text = re.sub(r"\bежедневно\b", "каждые 1 сутки", text)
    text = re.sub(r"\bеженедельно\b", "каждые 1 неделю", text)
    text = re.sub(r"(?<![\d.,])\d{1,3}([.,])\d{3}(?:\1\d{3})+(?!\d)", lambda m: m[0].replace(m[1], ""), text)
    text = re.sub(r"(?<=\d)['’_](?=\d{3}\b)", "", text)
    text = re.sub(r"\bво (?=втором квартале)", "в ", text)
    text = _QUARTER.sub(_quarter, text)
    text = re.sub(r"\b(меньше|ниже|больше|выше|менее|более) десятка\b", r"\1 10", text)
    text = _CARDINAL.sub(_number_words, text)
    text = re.sub(r"\bполтор[аы]\b", "1.5", text)
    text = re.sub(r"\bчетверть (?=часа|минуты)", "0.25 ", text)
    text = re.sub(r"\bминус (?=\d)", "-", text)
    if not any(c.isdigit() for c in text):
        return text
    text = _TIME.sub(_time, _DATE.sub(_date, text))
    text = re.sub(r"\b(\d{4}) (?:г\.|года?)(?=\s|[.,]|$)", r"\1 год", text)
    text = re.sub(r"(?<=\d) *[–—-] *(?=-?\d)", " до ", text)
    text = _RANGE.sub(lambda m: f"{m[1]}{m[3] or ''}{m[4] or ''} до {m[2]}{m[3] or ''}{m[4] or ''}", text)
    return _VALUE.sub(_quantity, text)


def tokens(text: str) -> list[str]:
    return re.findall(
        r"(?:invalid)?(?:date|time)\d+|quarter[1-4]|[+-]?\d+(?:\.\d+)?[a-z]*|[^\W\d_]+", canonical(text)
    )


def values(text: str) -> list[str]:
    return [word for word in tokens(text) if any(c.isdigit() for c in word)]
