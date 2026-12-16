"""Numerical features for each distinct literal answer in one dialogue."""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

NUM = re.compile(r"\d+(?:[.,]\d+|[ \u00a0]\d{3}(?!\d))*")
MILLION = re.compile(r"мил(?:л|ь)|млн|лям|лимон|мл\.|кк|kk")
THOUSAND = re.compile(r"ты[сщ]|тыр|(?<![а-яa-z])(?:т\.?р?|к|k)(?![а-яa-z])")
CURRENCY = re.compile(r"₽|\$|€|руб|(?<![а-яa-z])р(?![а-яa-z])")
PRICE_TOKEN = re.compile(
    r"\d+(?:[.,]\d+|[ \u00a0]\d{3}(?!\d))*(?:\s*(?:ты[сщ]\w*|млн|миллион\w*|лям\w*|[тkк]\b|руб\w*|р\b|₽))?"
)
REDACT = re.compile(r"<[^>]+>|\\u[0-9a-fA-F]{4}")
WORDS = dict(
    zip(
        "один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split(),
        range(1, 20),
    )
)
WORDS.update(
    dict(
        zip(
            "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(),
            range(20, 100, 10),
        )
    )
)
WORDS.update(
    dict(
        zip(
            "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(),
            range(100, 1000, 100),
        )
    )
)
WORDS.update(одна=1, одну=1, две=2, полтора=1.5, полторы=1.5, полтинник=50, сотку=100, сотка=100)


def parse_value(text):
    """Approximate amounts are features only. Predictions always use the source string."""
    text = text.lower()
    mult = 1
    if MILLION.search(text):
        mult = 1_000_000
    elif THOUSAND.search(text):
        mult = 1000
    match = NUM.search(text)
    if not match:
        num = sum(WORDS.get(w, 0) for w in text.split())
        if not num and mult > 1:
            num = 1
    else:
        number = "".join(match[0].split())
        groups = re.split("[.,]", number)
        if len(groups) > 1 and len(groups[-1]) != 3:
            number = "".join(groups[:-1]) + "." + groups[-1]
        else:
            number = "".join(groups)
        num = float(number)
    if not math.isfinite(num) or num > 1.0e13:
        num = 0
    return num, mult, num * mult


def relative(amt, ref):
    """Compare e.g. '350' and '360000' with shared order of magnitude."""
    if amt <= 0 or ref <= 0:
        return 0.0
    delta = math.log10(amt / ref)
    return delta - 3 * round(delta / 3)


@dataclass
class Span:
    turn: int
    start: int
    end: int
    score: float
    text: str
    number: float
    scale: int
    value: float


OFFER = r"\b(?:забер[еуё]|возьм|отдад|отда[мт]|купл|купим|продад|соглас|уступ|готов|дам\b|дава[йи]|могу|предлож[уи]|предлага|беру|бер[её]м|рассмотр|устроит|заплачу|договорим)"
LIMIT = r"\b(?:бюджет|укладыв|уложи|рассчитыв|расч[её]т|дороже|больше|макс|край|потолок|предел|имеется|располага|на руках|только|налич|не выше|не более|хотел)"
REJECT = r"\b(?:дорог|много|дешевле|не подойд|не подход|мало|нет\b|откаж|не интерес|неинтерес|не готов|не буду|не смогу|не потян)"
ALT = r"\b(?:предлагают|предложили|брали?|покупал|платил|отдал|стоит|стоил|продал|наш[её]л|видел|други[ех]|уже заказал)"
BUYBACK = r"\b(?:выкуп|скуп|отдам|хочу продать|готов отдать|продам|забер[её]те|возьм[её]те|купите|покупаете|дадите за)"
ASK = r"\b(?:за сколько|сколько (?:за|готов|хотите|предлож|даё|дае)|цен[ау]|бюджет|предлагайте|сумм|устроит|по деньгам|ваш вариант)"
TRADE = r"\b(?:обмен|доплат|меняю|бартер|доставк|пересыл|задат|аванс|предоплат|залог|комисси|скидк|сброс|скин|сниз)"
NON_MONEY = r"^\s*(?:%|км|кг|гб|gb|лет\b|дн|час|мин|мес|года?\b|м2|м²|кв|штук|шт\b|см\b|мм\b|этаж|соток|чел|метр|л[.\s]с|:[0-5]\d)"


def flag(expr, text):
    return int(re.search(expr, text) is not None)


def get_features(vertical, messages, locations):
    if not locations:
        return []
    texts = [m["text"].lower().replace("ё", "е") for m in messages]
    spans = []
    by_text = defaultdict(list)
    for turn, a, b, score in locations:
        raw = messages[turn]["text"][a:b]
        assert raw and not messages[turn]["side"]
        span = Span(turn, a, b, score, raw, *parse_value(raw))
        spans.append(span)
        by_text[raw].append(span)
    # Keep the most confident occurrence as the context for a repeated answer.
    candidates = [max(group, key=lambda s: s.score) for group in by_text.values()]
    candidates.sort(key=lambda s: -s.score)
    best = candidates[0]
    seller = []
    for i, m in enumerate(messages):
        if m["side"]:
            for match in PRICE_TOKEN.finditer(REDACT.sub(" ", texts[i])):
                amount = parse_value(match[0])[2]
                if amount:
                    seller.append((i, amount))
    sellers_before = Counter(i for i, _ in seller)
    turns = sorted({s.turn for s in spans})
    total_mass = math.exp(-max(best.score, 0)) + sum(
        math.exp(s.score - max(best.score, 0)) for s in spans
    )
    sale = any(not m["side"] and flag(BUYBACK, texts[i]) for i, m in enumerate(messages))
    features = []
    for rank, s in enumerate(candidates):
        i = s.turn
        raw = s.text.lower().replace("ё", "е")
        message = texts[i]
        left = message[: s.start].rstrip()
        right = message[s.end :].lstrip()
        prev = texts[i - 1] if i > 0 else ""
        nxt = texts[i + 1] if i + 1 < len(texts) else ""
        around = left[-48:] + " # " + right[:48]
        before = [v for j, v in seller if j < i]
        after = [v for j, v in seller if j > i]
        others = [c for c in candidates if c is not s]
        # Compare actual competing offers, ignoring subspans of this amount.
        competitors = [c for c in others if c.turn != i or c.end <= s.start or c.start >= s.end]
        rivals = [c for c in competitors if c.score >= max(-3, best.score - 8) and c.value > 0]
        diffs = [relative(s.value, c.value) for c in rivals]
        match_group = by_text[s.text]
        local = [c for c in spans if c.turn == i]
        inside = [c.score for c in local if c.start >= s.start and c.end <= s.end and c is not s]
        outside = [c.score for c in local if c.start <= s.start and c.end >= s.end and c is not s]
        d = {
            "goods": vertical == "Goods",
            "transport": vertical == "Transport",
            "realty": vertical == "Realty",
            "services": vertical == "Services",
            "score": s.score,
            "top_score": best.score,
            "score_gap": s.score - best.score,
            "other_gap": s.score - others[0].score if others else 30,
            "other_offer_gap": s.score - competitors[0].score if competitors else 30,
            "rank": rank,
            "prob_mass": sum(math.exp(c.score - max(0, best.score)) for c in match_group)
            / total_mass,
            "repeat_count": len(match_group),
            "repeated_turns": len({c.turn for c in match_group}),
            "same_amount": sum(c.value == s.value and c.value > 0 for c in competitors),
            "candidate_count": len(candidates),
            "span_count": len(spans),
            "turns_with_candidates": len(turns),
            "inside_max": max(inside, default=-40),
            "outside_max": max(outside, default=-40),
            "has_subspan": bool(inside),
            "part_of_longer": bool(outside),
            "value": s.value,
            "raw_number": s.number,
            "scale": s.scale,
            "currency": flag(CURRENCY, raw),
            "ends_zeroes": len(raw.rstrip("0")) < len(raw),
            "year_like": 1900 <= s.number <= 2035,
            "round100": s.number > 0 and s.number % 100 == 0,
            "round10": s.number > 0 and s.number % 10 == 0,
            "digits": sum(c.isdigit() for c in raw),
            "letters": sum(c.isalpha() for c in raw),
            "spaces": sum(c.isspace() for c in raw),
            "punctuation": flag(r"[.,]", raw),
            "ends_dot": raw.endswith("."),
            "span_len": len(raw),
            "rivals": len(rivals),
            "vs_top": relative(s.value, best.value),
            "vs_nearest_rival": diffs[0] if diffs else 0,
            "vs_largest": min(diffs, default=0),
            "vs_smallest": max(diffs, default=0),
            "larger_rivals": sum(x < 0 for x in diffs),
            "smaller_rivals": sum(x > 0 for x in diffs),
            "later_rivals": sum(c.turn > i for c in rivals),
            "earlier_rivals": sum(c.turn < i for c in rivals),
            "seller_before": len(before),
            "seller_after": len(after),
            "prior_seller_match": s.value in before,
            "later_seller_match": s.value in after,
            "vs_prior_seller": relative(s.value, before[-1]) if before else 0,
            "vs_next_seller": relative(s.value, after[0]) if after else 0,
            "seller_num_prev": sellers_before[i - 1],
            "seller_num_next": sellers_before[i + 1],
            "turn": i,
            "from_end": len(texts) - i - 1,
            "turn_fraction": i / max(1, len(texts) - 1),
            "first_turn_with_amount": i == turns[0],
            "last_turn_with_amount": i == turns[-1],
            "messages": len(texts),
            "msg_len": len(message),
            "msg_spans": len(local),
            "chars_before": len(left),
            "chars_after": len(right),
            "bare": not left and not right.strip(" !?.)"),
            "prev_seller": i > 0 and messages[i - 1]["side"],
            "next_seller": i + 1 < len(texts) and messages[i + 1]["side"],
            "near_offer": flag(OFFER, around),
            "offer_turn": flag(OFFER, message),
            "near_limit": flag(LIMIT, around),
            "limit_before": flag(LIMIT, left[-28:]),
            "near_reject": flag(REJECT, around),
            "rejection_after": flag(REJECT, right[:27]),
            "near_alternative": flag(ALT, around),
            "near_extra_charge": flag(TRADE, around),
            "extra_charge_before": flag(TRADE, left[-22:]),
            "non_price_unit": flag(NON_MONEY, right),
            "buyback_chat": sale,
            "prev_asks": flag(ASK, prev),
            "prev_rejects": flag(REJECT, prev),
            "next_rejects": flag(REJECT, nxt),
            "next_offer": flag(OFFER, nxt),
            "prev_offer": flag(OFFER, prev),
            "next_asks": flag(ASK, nxt),
            "next_limit": flag(LIMIT, nxt),
            "question": flag(r"^\s*\?", right),
            "offer_before": flag(
                r"\b(?:за|по|готов|даю|дам|давайте|хочу|до|в|отдам|есть|предлагаю|могу|максимум)$",
                left,
            ),
            "range_upper": flag(r"\d\s*(?:[—–-]|до|или)$", left),
            "range_lower": flag(r"^(?:[—–-]|до|или)\s*\d", right),
            "follows_num": flag(r"\d[.,: ]*$", left),
            "next_num": flag(r"^[.,: ]*\d", right),
            "suffix_outside": flag(r"^(?:[тркk]\b|руб|тыс|тыщ|млн|₽|лям)", right),
        }
        features.append((s.text, d))
    return features
