"""Calibrate the two QA branches, then bound the influence of semantic roles."""

import math
import re

from .money import money

N = "NONE"
# Parameters fitted on OOF predictions in Services. Top candidate vs. abstention.
COEFFICIENTS = (0.15075619857971118, 0.3988123929953625, -0.04733129038959038, 0.25127921914572426)
CUTOFF = 0.3826395039858282
POS = [1, 2, 3]
NEG = [0, 4, 5, 6, 7, 8]
NAMES = [
    "Прочие числа и обрывки",
    "Своё предложение или ставка",
    "Бюджет или его граница",
    "Продажа владельцем",
    "Чужая цена или цитата",
    "Прошлая сделка",
    "Сопутствующие суммы и расчёты",
    "Отказ от цены",
    "Объявление или уточнение тарифа",
]


def clean(text):
    return " ".join(text.lower().replace("ё", "е").split())


# Modifiers are not part of an amount. Only shorten a span to a candidate observed
# at the same place in the same buyer message. Never synthesize a string.
BEFORE = re.compile(r"^(?:(?:максимум|минимум|потолок|макс|край|бюджет|до|за|от)\s+)+", re.I)
AFTER = re.compile(r"(?:\s+(?:максимум|минимум|потолок|макс|край|крайняя|предел))+$", re.I)
NUM = re.compile(r"\d+")
NONPRICE = re.compile(
    r"^\s*(?:[%:]|чел|метр|м²|дн|год|лет|минут|час|км|шт|кг|месяц|вечера|утра|марта|апреля)"
)
PERSONAL = re.compile(
    r"\b(?:думал[аи]?|надеял[аи]?сь|рассчитыва[юл]\w*|ориентируюсь|рассматривал[аи]?|хотелось бы|планировал[аи]?)"
    r"(?:\s+(?:где[- ]то|что|максимум|на|от|за|до|по|около|в|районе|райне|примерно|будет|тысяч|тыс|всего|хотя бы|в пределах|уложиться|выйдет|стоит|обойдется)){0,5}$"
    r"|\b(?:моя цена|свою цену|цену вижу|цену предлагаю|предлагаю цену|оцениваю|по бюджету|готов[аы]? (?:платить|оплатить|заплатить|потратить|отдать)|могу (?:дать|заплатить|потратить)|готов[аы]? был[аи]?|я могу дать|потолок|уложитьс?я|располагаю|бюджет(?: на услугу)?|соглас[еа]н[аы]?)(?:\s+(?:это|за|на|до|по|от|из|около|в|примерно|не более|не больше|максимум|есть|районе|сейчас|где-то)){0,4}$"
)
FOLLOW = re.compile(
    r"^(?:бюджет|мой (?:потолок|бюджет)|уложи[тм]|потолок|готов[аы]? (?:отдать|заплатить|платить)|смогу (?:отдать|заплатить))\b|^уложим"
)
MONEY = re.compile(r"\d\s*(?:[ркkт]\b|руб|₽|тыс|тыщ|тр\b|т\.р)", re.I)
UNIT = re.compile(r"\b(?:за|по)\s+(?:од(?:ну|ин|но)|кажд\w+|1\b|[а-я]{2,})")


def refine(x):
    p = x["B"]
    if not x["top"]:
        return p, p, p, ""
    t, a, b, s, lit = x["top"][0]
    ms = x["messages"]
    line = ms[t]["text"]
    if p != "NONE":
        new = AFTER.sub("", BEFORE.sub("", p))
        if new != p and NUM.search(new):
            i = a + p.index(new)
            if [t, i, i + len(new)] in x["loc"]:
                return new, p, p, "boundary"
        return p, p, p, ""
    if s < -7 or not NUM.search(lit):
        return p, p, p, ""
    left = clean(line[:a])[-90:].rstrip(" ,:-—.")
    right = clean(line[b:])[:65].lstrip(" ,.—")
    if NONPRICE.match(right):
        return p, p, p, ""
    budget = bool(PERSONAL.search(left) or FOLLOW.search(right))
    if re.search(
        r"(?:не готов|не могу|не думал|не рассчитывал|ваш бюджет|какой бюджет|у вас бюджет|скидку|предоплат|аванс|доплат|залог)",
        left[-36:],
    ):
        budget = False
    rate = False
    if MONEY.search(lit):
        reply = " ".join(clean(m["text"]) for m in ms[t + 1 : t + 6] if m["side"])
        amount = NUM.search(lit)[0]
        repeat = bool(re.search(r"(?<!\d)" + amount + r"(?!\d)", reply))
        unit = bool(
            UNIT.search(reply)
            or UNIT.search(right)
            or re.search(r"\b(?:один|одна|одно|кажд\w+) [а-я]+\s*$", left)
        )
        rate = bool(
            unit
            and repeat
            and MONEY.search(reply)
            and (
                len(set(NUM.findall(reply))) >= 2
                or re.search(r"миним|дешев|мало|не получится|не смо|не найд|низк|таких цен", reply)
            )
        )
    return (
        p,
        lit if budget else p,
        lit if rate else p,
        "personal" if budget else "rate" if rate else "",
    )


RATE = re.compile(
    r"(?<!\d)(\d+(?:[.,]\d+| \d{3})*\s*(?:(?:тыс\w*|тыщ\w*|[тkк])\s*)?(?:руб\w*|р\b|₽)?)"
    r"\s*(?:за\s+|/\s*|в\s+)(?:кажд\w+\s+|од(?:ин|ну|но)\s+|1\s+)?([а-я]{2,})"
)
INQUIRY = re.compile(
    r"^(?:бюджет|потолок)\s+(?:како|сколько|у вас|порекомендуете|посоветуете)|^(?:это|или|а это)\b"
)
EXCLUDED = re.compile(
    r"^(?:эт[оиу]|вс[ею]|что|как|сколько|так\w*|вас|нас|мне|меня|него|нее|них|то|счет|районе|стоимость|общем|какую|сумму|целом|время)$"
)


def rate_confirmation(ms, t, price):
    value = money(price)
    if not value.certain or not value.value:
        return False
    for msg in ms[t + 1 : t + 6]:
        if not msg["side"]:
            continue
        for match in RATE.finditer(clean(msg["text"])):
            quote = money(match[1])
            if (
                quote.certain
                and quote.value == value.value
                and not (value.currency and quote.currency and value.currency != quote.currency)
                and not EXCLUDED.fullmatch(match[2])
            ):
                return True
    return False


def apply(x):
    orig = x["B"]
    if not x["top"]:
        return orig, ""
    t, a, b, s, lit = x["top"][0]
    ms = x["messages"]
    assert ms[t]["text"][a:b] == lit and not ms[t]["side"]
    trim, offer, rate, reason = refine(x)
    if orig != "NONE":
        return trim, reason
    tail = clean(ms[t]["text"][b:]).lstrip(" ,.—")
    if INQUIRY.search(tail):
        return orig, ""
    if offer != "NONE":
        return offer, "personal"
    if rate != "NONE" and rate_confirmation(ms, t, rate):
        return rate, "rate"
    return orig, ""


def compute(ms, spans, weights=COEFFICIENTS, cut=CUTOFF):
    if not spans:
        return dict(
            candidate=N,
            base=N,
            prob=0.0,
            none=1.0,
            fixed=False,
            rule="",
            top=N,
            turn=0,
            a=0,
            b=0,
            k=0,
        )
    old, full, bias, penalty = weights
    z = [old * s[4] + full * s[5] for s in spans]
    unique = {}
    for ix in sorted(range(len(spans)), key=lambda i: -z[i]):
        unique.setdefault(spans[ix][3], ix)
    ranked = list(unique.values())
    best = ranked[0]
    k = len(ranked)
    s0 = z[best]
    none = bias + penalty * math.log(k)
    denom = math.exp(none - s0) + sum(math.exp(z[t] - s0) for t in ranked)
    prob = 1.0 / denom
    pnone = math.exp(none - s0) / denom
    j, a, b, lit, s_old, s_full = spans[best]
    loc = [list(s[:3]) for s in spans]
    top = [(*spans[t][:3], z[t] / (old + full), spans[t][3]) for t in ranked[:3]]
    data = dict(loc=loc, messages=ms, top=top)
    pos, positive_rule = apply(dict(data, B=lit))
    neg, negative_rule = apply(dict(data, B=N))
    base, rule = (pos, positive_rule) if prob > cut else (neg, negative_rule)
    fixed = rule in ("personal", "rate")
    candidate = base if base != N else pos
    assert candidate != N and candidate in ms[j]["text"]
    assert base == (candidate if fixed or prob > cut else N)

    return dict(
        candidate=candidate,
        base=base,
        prob=prob,
        none=pnone,
        fixed=fixed,
        rule=rule,
        top=lit,
        turn=j + 1,
        a=a,
        b=b,
        k=k,
    )


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def adjust(r, sem):
    q = r["pair"]
    if not q["k"] or q["fixed"]:
        return r["base"], q["prob"]
    # Preserve the selected original string. Bound semantic change to 0.5 in log odds.
    p = q["prob"]
    if p <= 0 or p >= 1:
        return r["base"], p
    v = sigmoid(math.log(p / (1 - p)) + sem - 0.5)
    return (q["candidate"] if v > r["threshold"] else N), v
