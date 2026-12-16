"""Amount features only. Never replace a buyer's original string in the output."""

import math
import re
from dataclasses import dataclass
from functools import lru_cache

from .features import WORDS

NUMBERS = {
    **WORDS,
    "пятерку": 5,
    "десятку": 10,
    "единичку": 1,
    "сотню": 100,
    "сотня": 100,
    "сотен": 100,
    "сотни": 100,
    "двух": 2,
    "трех": 3,
    "четырех": 4,
    "пяти": 5,
    "шести": 6,
    "семи": 7,
    "восьми": 8,
    "девяти": 9,
    "десяти": 10,
    "сорока": 40,
    "ста": 100,
    "двухсот": 200,
    "трехсот": 300,
    "четырехсот": 400,
    "пятисот": 500,
    "шестисот": 600,
    "семисот": 700,
    "восьмисот": 800,
    "девятисот": 900,
}
MIL = r"(?:миллион\w*|милион\w*|мильон\w*|млн|лям(?:а|ов|он)?|лимон\w*|милл?|миль|мл|мр|м|кк|kk)"
THS = r"(?:тыс\w*|тыщ\w*|тис\w*|тыр\w*|косар\w*|тсч|тиш|тч|тр|[ткk])"
CURRENCY = r"(?:руб\w*|р|рэ|доллар\w*|евро|usd|eur|₽|\$|€)"
MULT = re.compile(rf"({MIL}|{THS})(?![а-яa-z])")
MILLION = re.compile(MIL + "$")
SCALE = r"(?:" + MIL + "|" + THS + r")"
NUMBER = re.compile(r"\d+(?:\s*[.,'’]\s*\d+|[ \t]+\d{3}(?!\d))*")
FEE = re.compile(
    r"(?:/|\bза\s+|\bв\s+)(?:1\s*)?(месяц|мес|час|сутки|день|шт|штук\w*|кв\w*|м2|кг)\b"
)
FX = re.compile(r"\$|доллар|usd|€|евро|eur|₽|руб|(?<![а-яa-z])р(?![а-яa-z])")
OTHER = re.compile(
    r"^\s*(?:%|км\b|кг\b|гб\b|год[ау]?\b|лет\b|дней\b|кв\.?\s*м|м²|см\b|шт\b|штук|минут|час|этаж|клапан|колес|кубов|пробег|моточас)"
)
OFFER = re.compile(
    r"\b(?:забер|возьм|отдад|отдам|даю\b|дам\b|могу|купл|готов|выкуп|по рукам|предлаг|предлож[уи]|дава[йи]|устроит|устраив|договор|соглас|рассмотр|заплачу|на руках|бюджет|укладыв|уложи|потолок|макс|край|предел|рассчитыв)"
)
CONTRA = re.compile(
    r"\b(?:мне предложили|мне давали|мне отдают|в другом месте|на авито есть|перепродаж|видел|брал[аи]?\b|покупал|платил|отдал[аи]?\b|дал[аи]\b|предлагали|предложили|уже купил|заказал|продал[аи]?\b|стоит\b|стоил|ремонт обойд|вложил|оцени[лв]|оценили|нашел)"
)
DISCOUNT = re.compile(
    r"\b(?:скин\w*|скидк\w*|уступ\w*|подвин\w*|сбро[сш]\w*|сниз\w*|убер\w*|торг)\s*(?:на\s*)?$"
)
EXTRA = re.compile(r"\b(?:допла|добавлю|оценк|взнос|залог|аванс|задат|комисси|пересылк|за доставк)")
DENIED = re.compile(
    r"\b(?:не отдам|не возьму|не готов|не смогу|не потяну|дорого|не устраивает|не заберу|не рассматриваю)"
)
CORRECT = re.compile(
    r"\b(?:ошиб|поправ|опечат|перепута|имел.?\s+в виду|хотел.?\s+написать|не туда отправ|не ту цифр|промахнул)"
)


@dataclass(frozen=True)
class Amount:
    value: float = 0.0
    scale: int = 1
    explicit: bool = False
    currency: str = ""
    period: str = ""
    kind: str = "unknown"
    certain: bool = False


def number(raw, explicit_scale=False):
    s = re.sub(r"[\s'’]", "", raw)
    bits = re.split("[.,]", s)
    if len(bits) > 1 and (
        len(bits[-1]) != 3 or (len(bits) == 2 and explicit_scale and len(bits[0]) < 3)
    ):
        return float("".join(bits[:-1]) + "." + bits[-1])
    return float("".join(bits))


def multiplier(s):
    return 1000000 if MILLION.fullmatch(s) else 1000


@lru_cache(maxsize=40000)
def money(raw):
    s = " ".join(raw.lower().replace("ё", "е").split()).strip(" .,?!")
    fx = FX.search(s)
    currency = (
        (
            "USD"
            if fx[0] in ("usd", "$") or fx[0].startswith("доллар")
            else "EUR"
            if fx[0] in ("eur", "евро", "€")
            else "RUB"
        )
        if fx
        else ""
    )
    rate = FEE.search(s)
    unit = rate[1][:3] if rate else ""
    if rate:
        s = s[: rate.start()].strip()
    s = re.sub(r"\s*\+\s*(?:ку|коммунал\w*|счетчик\w*)$", "", s).strip()

    def result(v, m, kind, sure=True):
        if not math.isfinite(v) or not 0 < v < 1.0e13:
            return Amount()
        return Amount(round(v, 4), m, m > 1 or bool(currency), currency, unit, kind, sure)

    if not s or re.search(r"[:%]|[-—–+]|\d\s*(?:или|до)\s*\d", s):
        return Amount()
    if not re.search(r"\d", s):
        if re.fullmatch(r"полмиллиона(?:\s+руб\w*)?", s):
            return result(500000, 1000000, "words")
        ws = re.findall(r"[а-яa-z]+", s)
        total = cur = 0
        last = highest = 1
        for w in ws:
            if w in ("сотен", "сотни") and 0 < cur < 10:
                cur *= 100
            elif w in NUMBERS:
                cur += NUMBERS[w]
            elif re.fullmatch(SCALE, w):
                last = multiplier(w)
                highest = max(last, highest)
                total += (cur or 1) * last
                cur = 0
            elif not re.fullmatch(CURRENCY, w):
                return Amount()
        if last == 1000000 and 0 < cur < 1000:
            cur *= 1000
        return result(
            total + cur, highest, "words", bool(total + cur) and (len(ws) > 1 or len(s) > 2)
        )
    prefix = re.fullmatch(r"(тыс\w*|тыщ\w*|миллион\w*|мил|руб\w*)\s+(?:за\s+)?(.+)", s)
    if prefix:
        s = prefix[2] + " " + prefix[1]
    split = re.fullmatch(r"(\d)\s+(\d{1,2})", s)
    if split:
        return result(int(split[1] + split[2]), 1, "split", False)
    n = NUMBER.match(s)
    if not n:
        return Amount()
    tail = s[n.end() :].lstrip(" .")
    mark = MULT.match(tail)
    scale = multiplier(mark[0]) if mark else 1
    tail = tail[mark.end() :].lstrip(" .") if mark else tail
    amount = number(n[0], scale > 1) * scale
    kind = "explicit" if scale > 1 else "grouped" if re.search(r"[ .,]", n[0]) else "digits"
    if scale == 1000000 and tail and tail[0].isdigit():
        extra = NUMBER.match(tail)
        rest = tail[extra.end() :].lstrip(" .")
        suffix = MULT.match(rest)
        value = number(extra[0])
        if suffix and multiplier(suffix[0]) != 1000:
            return Amount()
        if suffix:
            rest = rest[suffix.end() :].lstrip(" .")
        amount += value * (1000 if suffix or value < 1000 else 1)
        tail = rest
        kind = "mixed"
    if tail and not re.fullmatch(rf"(?:{CURRENCY}|ть)", tail):
        return Amount()
    return result(amount, scale, kind)
