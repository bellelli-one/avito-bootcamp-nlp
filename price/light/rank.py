"""Rank up to three distinct strings. NONE remains the extractor's decision."""

import json
import math
import re

import numpy as np
from catboost import CatBoostRanker, Pool

from .features import (
    ASK,
    REJECT,
    flag,
    get_features,
    parse_value,
    relative,
)

PARAMS = dict(
    iterations=350,
    depth=6,
    learning_rate=0.055,
    l2_leaf_reg=4,
    random_seed=73,
    thread_count=6,
    verbose=False,
    allow_writing_files=False,
)


def extract(r, locations):
    assert "target" not in r
    ms = json.loads(r["payload"])
    spans = []
    for t, a, b, s in locations:
        assert not ms[t]["side"] and 0 <= a < b <= len(ms[t]["text"]) and math.isfinite(s)
        literal = ms[t]["text"][a:b]
        assert literal != "NONE"
        spans.append((t, a, b, float(s), literal))
    best = {}
    for v in sorted(spans, key=lambda x: -x[3]):
        if v[4] not in best:
            best[v[4]] = v
            if len(best) == 3:
                break
    ans = next(iter(best.values())) if best else None
    option = list(best)
    return dict(
        chat_id=r["chat_id"],
        vertical=r["vertical"],
        messages=ms,
        top=list(best.values()),
        choices=["NONE", *option],
        occurrences=[x[:4] for x in spans if x[4] in best],
        B=ans[4] if ans and ans[3] > 0 else "NONE",
    )


def choose(x, scores):
    assert len(scores) == len(x["choices"]) and all(math.isfinite(s) for s in scores)
    if len(scores) == 1:
        return "NONE", "NONE"
    j = max(range(1, len(scores)), key=scores.__getitem__)
    price = x["choices"][j]
    return (price if x["B"] != "NONE" else "NONE", price if scores[j] > scores[0] else "NONE")


AMEND = (
    r"\b(?:ошиб|поправ|опечат|то есть|имел. в виду|хотел. напис|точнее|в смысле|не туда|перепут)"
)
FULFIL = (
    r"\b(?:сразу|завтра|сегодня|налич|приед|забер|вые[зх]|договорим|по рукам|беру|соглас|устраив)"
)
EXTRA = r"\b(?:обмен|меняю|бартер|доплат|добавлю|взнос|залог|аванс|задат|рассроч)"
DISCOUNT = r"\b(?:скин|скид|уступ|сни[зж]|сброс|подвин|сбить|торг)"
SPECS = r"^(?:[\s.,\-]*)?(?:лет\b|дней|год|км|кг|минут|процент|шт|мес|метр|час|м2|м²|литр|соток|моточас|чел|руб/|%)"
HIST = r"\b(?:взял|брал|оценил|предлагал|купил|продал|обошл|обходит|отдавал|дали|наш.л|видел|сделал|предложил[иа]|другом|другие|там за)"
AMOUNT = r"\b(?:цен[аеу]|денег|деньг|предел|сумм|потолок|бюджет|стоим|максим|миним|рассчит)"


def extra(x):
    top = x["top"]
    ms = x["messages"]
    txt = [m["text"].lower().replace("ё", "е") for m in ms]
    normalized = [parse_value(z[-1])[2] for z in top]
    f = []
    for j, (t, a, b, s, raw) in enumerate(top):
        cash = normalized[j]
        prior = next(
            (
                txt[k]
                for k in range(t - 1, -1, -1)
                if ms[k]["side"] and not txt[k].startswith("<image")
            ),
            "",
        )
        next_s = next(
            (
                txt[k]
                for k in range(t + 1, len(ms))
                if ms[k]["side"] and not txt[k].startswith("<image")
            ),
            "",
        )
        following = " ".join(txt[k] for k in range(t + 1, min(t + 4, len(ms))) if not ms[k]["side"])
        context = txt[t]
        left = context[:a].rstrip()
        right = context[b:].lstrip()
        others = [
            i
            for i, (w, other_start, h, _, _) in enumerate(top)
            if i != j and (t != w or b <= other_start or a >= h)
        ]
        # If a rival uses implicit thousands, align orders of magnitude only for comparisons.
        compare = [(i, relative(cash, normalized[i])) for i in others if cash and normalized[i]]
        plausible = [(i, d) for i, d in compare if abs(d) < 0.48 and top[i][3] > -4]
        ties = [i for i, d in compare if abs(d) < 1.0e-6]
        overlap = [k for k in range(len(top)) if k != j and k not in others]
        props = dict(
            top2_gap=top[0][3] - top[1][3] if len(top) > 1 else 40.0,
            n_positive=sum(z[3] > 0 for z in top),
            n_close=sum(z[3] >= top[0][3] - 3 for z in top),
            n_opponents=len(others),
            n_overlap=len(overlap),
            overlap_longer=sum(len(top[k][-1]) > len(raw) for k in overlap),
            overlap_diff=max([s - top[k][3] for k in overlap], default=-40),
            opponent_diff=min([s - top[k][3] for k in others], default=40),
            higher=sum(d < -0.00001 for k, d in plausible),
            lower=sum(d > 0.00001 for k, d in plausible),
            higher_after=any(d < -0.00001 and top[k][:2] > (t, a) for k, d in plausible),
            higher_before=any(d < -0.00001 and top[k][:2] < (t, a) for k, d in plausible),
            rises=any(d > 0.00001 and top[k][:2] < (t, a) for k, d in plausible),
            price_fraction=min([abs(d) for k, d in plausible], default=1.0),
            same_earlier=any(top[k][:2] < (t, a) for k in ties),
            same_later=any(top[k][:2] > (t, a) for k in ties),
            other_in_turn=any(top[k][0] == t for k in others),
            after_last_offer=all(top[k][:2] < (t, a) for k in others),
            max_close=bool(plausible) and all(d >= -0.00001 for k, d in plausible),
            asks_previous=flag(ASK, prior),
            asks_about_money=flag(AMOUNT, prior),
            previous_refusal=flag(REJECT, prior),
            next_seller_refuses=flag(REJECT, next_s),
            next_seller_asks=flag(ASK, next_s),
            next_seller_ready=flag(FULFIL, next_s),
            amend_next=flag(AMEND, following),
            amend_here=flag(AMEND, context),
            ready_here=flag(FULFIL, context),
            ready_next=flag(FULFIL, following),
            reject_follow=flag(REJECT, following),
            alternative_here=flag(HIST, left[-50:]),
            trade_here=flag(EXTRA, context),
            trade_prev=flag(EXTRA, prior),
            discount=flag(DISCOUNT, context),
            discount_on=flag(DISCOUNT, left[-25:]) and left.endswith("на"),
            delivery=flag("достав|пересыл", context),
            deliver_only=flag("достав|пересыл", left[-15:]),
            spec_after=flag(SPECS, right),
            on_thing=flag(r"\b(?:за|до|по)$", left[-14:]),
            literal_words=not re.search(r"\d", raw),
            length1=len(raw) == 1,
            sentence_end=not right.strip(" .!?"),
            raw_dot=raw.endswith("."),
            punctuation_inside=any(c in raw for c in "?-/+:"),
            m_lower=flag(r"^(?:[.,]\d+)|^\s*(?:тр|млн|мил|руб|тыщ|тыс|[ркт])\b", right),
            first_number=not re.search(r"\d", left),
            last_number=not re.search(r"\d", right),
            label_numbered=flag(r"(?:^|\n)\s*\d+[.) ]", context) and "\n" in context,
        )
        f.append(props)
    return f


def matrix(rows):
    groups = []
    truth = []
    values = []
    names = None
    for idx, x in enumerate(rows):
        if not x["top"]:
            groups.append((len(values), len(values)))
            continue
        # Only the three kept strings (including their repeats) reach this ranker.
        raw = get_features(x["vertical"], x["messages"], x["occurrences"])
        feat = dict(raw)
        assert set(feat) == set(x["choices"][1:])
        additions = extra(x)
        begin = len(values)
        for rank, price in enumerate(x["choices"][1:]):
            features = {**feat[price], **additions[rank]}
            features["rank"] = rank
            features["is_none"] = 0
            if names is None:
                names = list(features)
            assert list(features) == names
            if rank == 0:
                # The null vector carries only dialogue-level context and a null flag.
                shared = {
                    "goods",
                    "transport",
                    "realty",
                    "services",
                    "top_score",
                    "top2_gap",
                    "n_positive",
                    "n_close",
                    "messages",
                    "candidate_count",
                    "buyback_chat",
                }
                values.append(
                    [float(features[k]) if k in shared else float(k == "is_none") for k in names]
                )
                truth.append(int(x.get("label", -1) == 0))
            values.append(list(features.values()))
            truth.append(int(x.get("label", -1) == rank + 1))
        groups.append((begin, len(values)))
    arr = np.array(values, dtype=np.float32)
    assert np.isfinite(arr).all() and len(arr) == len(truth)
    return groups, names, arr, np.array(truth, dtype="int32")


def fit(meta, idx, path=None):
    groups, names, features, y = meta
    ix = []
    g = []
    for j, i in enumerate(idx):
        a, b = groups[i]
        assert 2 <= b - a <= 4 and y[a:b].sum() == 1
        ix.extend(range(a, b))
        g.extend([j] * (b - a))
    data = Pool(features[ix], label=y[ix], group_id=g, feature_names=names)
    model = CatBoostRanker(loss_function="QuerySoftMax", **{**PARAMS, "thread_count": 5})
    model.fit(data)
    if path:
        model.save_model(str(path))
    return model


def infer(model, meta, idx):
    groups, names, features, _ = meta
    assert model.feature_names_ == names
    ix = [j for i in idx for j in range(*groups[i])]
    scores = model.predict(features[ix], thread_count=4)
    pos = 0
    out = []
    for i in idx:
        a, b = groups[i]
        out.append(scores[pos : pos + b - a].tolist() if a < b else [0.0])
        pos += b - a
    assert pos == len(scores)
    return out
