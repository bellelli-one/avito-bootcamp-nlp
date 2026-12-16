"""Two disjoint stages. Keep the public test out of both, even by normalized text."""

import json
import random
import re
from collections import defaultdict

from price.io import read_csv, unique

junk = re.compile(
    r"<[A-Z_]+(?:-#\d+)?>|\\u[dD][89aAbB][0-9A-Fa-f]{2}\\u[dD][c-fC-F][0-9A-Fa-f]{2}|[\U0001F300-\U0001FAFF\uFE0F\u200D]"
)
hello = re.compile(
    r"(здравствуйте|здравствуй|привет|доброе утро|добрый (день|вечер)|спасибо)[\s!.,)🙂]*", re.I
)


def norm(r):
    turns = []
    for m in json.loads(r["payload"]):
        s = junk.sub(" ", m["text"]).strip()
        if not s or hello.fullmatch(s):
            continue
        x = dict(side=m["side"], text=s)
        if not turns or turns[-1] != x:
            turns.append(x)
    group = tuple((m["side"], " ".join(m["text"].casefold().split())) for m in turns)
    return r["chat_id"], group, [r["vertical"], turns, r.get("target")]


SYSTEM = (
    "Извлеки последнюю сумму, которую инициатор переписки предлагает заплатить за товар, транспорт, "
    "объект недвижимости или услугу либо называет своим бюджетом. Ответ дословно из его реплики. "
    "Отличай цену от суммы скидки, отдельной доплаты, доставки, чужой цены, даты и количества."
)
RULES = {
    "plain": "Верни только исходный фрагмент или NONE.",
}
SPEAKERS = ("Инициатор: ", "Ответчик: ")


def prefix(row, tok):
    cat, turns, _ = norm(row)[2]
    text = cat + "\n" + "\n".join(SPEAKERS[int(m["side"])] + m["text"] for m in turns)
    messages = [
        {"role": "system", "content": SYSTEM + " " + RULES["plain"]},
        {"role": "user", "content": text},
    ]
    return tok.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )


def prepare(folder):
    val = read_csv(folder / "val.csv")
    test = read_csv(folder / "test.csv")
    train = read_csv(folder / "train.csv")
    test_ids = set(unique(test))
    test_groups = {norm(r)[1] for r in test}
    held_ids = test_ids | set(unique(val))
    held_groups = test_groups | {norm(r)[1] for r in val}
    by_id = defaultdict(set)
    by_text = defaultdict(set)
    for r in train:
        i, g, (cat, _, y) = norm(r)
        by_id[i].add((g, y, cat))
        by_text[g].add(y)
    seen = set()
    fit = []
    for r in train:
        i, g, (cat, ms, y) = norm(r)
        if i in held_ids or g in held_groups or not ms:
            continue
        if len(by_id[i]) != 1 or len(by_text[g]) != 1 or (g, cat) in seen:
            continue
        if y != "NONE" and not any(not m["side"] and y in m["text"] for m in ms):
            continue
        seen.add((g, cat))
        fit.append(r)
    extra = [r for r in val if r["chat_id"] not in test_ids and norm(r)[1] not in test_groups]
    return fit, extra


def minibatches(lengths, seed):
    """Shuffle in blocks, then pack within a 768-token budget. Long samples run alone."""
    gen = random.Random(seed)
    perm = list(range(len(lengths)))
    gen.shuffle(perm)
    result = []
    for first in range(0, len(perm), 128):
        current = []
        for j in sorted(perm[first : first + 128], key=lengths.__getitem__):
            if current and lengths[j] * (1 + len(current)) > 768:
                result.append(current)
                current = []
            current.append(j)
        if current:
            result.append(current)
    gen.shuffle(result)
    return result
