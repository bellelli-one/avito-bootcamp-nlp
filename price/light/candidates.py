"""Extract an exact buyer price span using the saved tokenizer and span ranker."""

import json
import re
from collections import Counter
from dataclasses import dataclass

from tokenizers import ByteLevelBPETokenizer
from transformers import AutoTokenizer

from price.io import ASSETS

WINDOW = 384
OVERLAP = 80
ATOM = re.compile(r"\d+|[^\W\d_]+|\s+|.", re.UNICODE)
MASK = re.compile(r"<[A-Za-z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}")
END = ""
NUMBER_WORDS = set(
    """
один одна одну одно два две три четыре пять шесть семь восемь девять десять одиннадцать
двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать
двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто двести триста
четыреста пятьсот шестьсот семьсот восемьсот девятьсот полтора полторы половиной
тысяча тысячи тысяч тысячу тыща тыщи тыщ тыщу сотка сотку сотен полтинник
миллион миллиона миллионов миллионы полмиллиона лям ляма лямов лимон миллиард миллиарда
рублей рубля рубль руб тыс млн тр тыр
""".split()
)


def shape_tokens(s):
    return ["#" if a.isdigit() else " " if a.isspace() else a.casefold() for a in ATOM.findall(s)]


class PriceForms:
    def __init__(self, forms):
        self.trie = {}
        self.forms = sorted(set(tuple(f) for f in forms))
        for form in self.forms:
            branch = self.trie
            for atom in form:
                branch = branch.setdefault(atom, {})
            branch[END] = True

    @classmethod
    def from_train(cls, targets):
        forms = {tuple(shape_tokens(s)) for s in targets}
        # A currency suffix can follow a decimal or a grouped sum even if that
        # particular combination never occurred among the training targets.
        suffixes = {()}
        for form in forms:
            if form and form[0] == "#":
                suffix = form[len(form) - form[::-1].index("#") :]
                suffixes.add(suffix)
        digits = {("#",)}
        for sep in (".", ",", " ", ":"):
            digits.update({("#", sep, "#"), ("#", sep, "#", sep, "#")})
        forms.update(n + s for n in digits for s in suffixes)
        return cls(forms)

    def find(self, text):
        # Replace markup by an equal number of blanks to preserve all offsets.
        masked = MASK.sub(lambda m: "\n" * len(m[0]), text)
        atoms = list(ATOM.finditer(masked))
        keys = [
            ("#" if m[0].isdigit() else " " if m[0].isspace() else m[0].casefold()) for m in atoms
        ]
        found = set()
        for i, k in enumerate(keys):
            branch = self.trie
            if k in branch:
                for j in range(i, len(keys)):
                    branch = branch.get(keys[j])
                    if branch is None:
                        break
                    if END in branch:
                        found.add((atoms[i].start(), atoms[j].end()))
            if k in NUMBER_WORDS:
                found.add((atoms[i].start(), atoms[i].end()))
                j = i
                while (
                    j + 2 < len(keys)
                    and j < i + 14
                    and keys[j + 1] == " "
                    and keys[j + 2] in NUMBER_WORDS
                ):
                    j += 2
                    found.add((atoms[i].start(), atoms[j].end()))
        return sorted((a, b) for a, b in found if "\n" not in masked[a:b])


@dataclass
class Document:
    ids: list
    # (window, first token, last token, verbatim span)
    candidates: list


def prepare(row, tokenizer, forms, locations=None):
    lines = ["Категория: " + row["vertical"]]
    source_len = len(lines[0])
    pieces = []
    messages = json.loads(row["payload"]) if "payload" in row else row["messages"]
    for msg_idx, m in enumerate(messages):
        role = "Продавец: " if m["side"] else "Покупатель: "
        text = m["text"]
        shift = source_len + 1 + len(role)
        if not m["side"]:
            pieces.extend(
                (shift + a, shift + b, text[a:b], msg_idx, a, b) for a, b in forms.find(text)
            )
        lines.append(role + text)
        source_len = shift + len(text)
    if not pieces:
        return Document([], [])
    enc = tokenizer(
        "\n".join(lines),
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_token_type_ids=False,
        return_attention_mask=False,
        verbose=False,
    )
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    starts = {a: i for i, (a, b) in enumerate(offsets)}
    ends = {b: i for i, (a, b) in enumerate(offsets)}
    size = WINDOW - 2
    step = size - OVERLAP
    windows = {}
    candidates = []
    for a, b, raw, msg_idx, local_start, local_end in pieces:
        if a not in starts or b not in ends:
            continue
        left, right = starts[a], ends[b]
        # Assign to exactly one window, preferring context on both sides.
        first = max(0, (right - size + step) // step)
        last = min(left // step, max(0, (len(ids) - size + step - 1) // step))
        if last < first:
            continue
        index = max(
            range(first, last + 1), key=lambda j: min(left - step * j, step * j + size - 1 - right)
        )
        off = index * step
        wi = windows.setdefault(off, len(windows))
        candidates.append((wi, left - off + 1, right - off + 1, raw))
        if locations is not None:
            locations.append((msg_idx, local_start, local_end))
    packed = [
        [tokenizer.cls_token_id, *ids[off : off + size], tokenizer.sep_token_id] for off in windows
    ]
    return Document(packed, candidates)


_W = r"[^\S\r\n]*"
_SEP = rf"(?:{_W}[.,’\x27]{_W}|[ \t\u00a0\u202f]+(?=\d{{3}}(?!\d)))"
_NUM = rf"\d+(?:{_SEP}\d+){{0,2}}"
_MILL = (
    r"(?:мил{1,2}ион(?:а|ов)?|мильон(?:а|ов)?|млн|милл?|мл|миль|"
    r"лям(?:а|ов)?|лимон(?:а|ов)?|м)"
)
_THOU = (
    r"(?:тыс(?:яч(?:а|и|у|е)?|ч)?|тыщ[аиу]?|ты[рч]|тис(?:яч[аи]?|ич)?|"
    r"тсч|тр|[тkк])"
)
_CURRENCY = (
    r"(?:[₽$€]|(?:р|руб(?:л(?:ь|я|ей|и))?|рэ|евро|доллар(?:а|ов)?|"
    r"дирхам(?:а|ов)?)(?![^\W\d_]))"
)
_JOIN = rf"{_W}(?:\.{_W})?"
_SCALE = rf"(?:{_MILL}|{_THOU})(?![^\W\d_])"
_UNITS = (
    r"(?:час(?:а|ов)?|ч|сутки|день|месяц|мес|квадрат|кв\.?\s?м|м[²2]|"
    r"человека|чел|куб|кг|штуку|шт)(?!\w)"
)
_EXTRA = (
    rf"(?:{_W}(?:/|\bв\b|\bза\b){_W}(?:1{_W})?{_UNITS}|"
    rf"{_W}(?:\+|\bс\b){_W}(?:ку|к\.у\.?|коммуналк[ауи]|коммунальные|сч[её]тчики)(?!\w))"
)
_GENITIVE = (
    r"(?:двухсот|тр[её]хсот|четыр[её]хсот|пятисот|шестисот|семисот|восьмисот|девятисот|"
    r"двух|тр[её]х|четыр[её]х|пяти|шести|семи|восьми|девяти|десяти|двадцати|"
    r"тридцати|сорока|пятидесяти|шестидесяти|семидесяти|восьмидесяти|девяноста|ста)"
)
_COLLOQUIAL = (
    r"(?:единичку|пят[её]рку|десятку|сотню|тысч[ауи]?|косарь|косар(?:я|ей)|лямон|милион|мильон)"
)
_START = re.compile(r"\d+")
_NUMBER = re.compile(_NUM)
_SUFFIX = re.compile(rf"{_JOIN}{_SCALE}", re.I)
_RUB = re.compile(rf"{_JOIN}{_CURRENCY}", re.I)
_SECOND = re.compile(rf"{_JOIN}{_MILL}(?:{_W}\.){{0,3}}{_W}\d{{2,3}}(?:[. ]\d{{3}})?(?!\d)", re.I)
_PAY = re.compile(_EXTRA, re.I)
_WORDS = re.compile(rf"(?<!\w)(?:{_COLLOQUIAL}|{_GENITIVE}(?:\s+(?:тысяч|миллионов))?)(?!\w)", re.I)
_BEFORE = re.compile(rf"(?<!\w)(?:тысяч|тыщ|тыс|миллион|мил|рубля|рублей)\s+(?:за\s+)?{_NUM}", re.I)
_ABBR = re.compile(r"(?:млн|мл|мил|тыс|руб|тр|[ртм])$", re.I)
_VERBAL_UNIT = re.compile(rf"\s+(?:в|за)\s+(?:1\s*)?{_UNITS}$", re.I)
_SINGLE_INITIAL = re.compile(r"(?<![а-яё])[ртм]\.$", re.I)
_SCALE_WITH_RUB = re.compile(rf"{_SCALE}{_JOIN}р\.$", re.I)


def extra_spans(text):
    """Compositional number, scale, currency and rate rules, including mixed units."""
    masked = MASK.sub(lambda m: "\n" * len(m[0]), text)
    for expr in (_WORDS, _BEFORE):
        for m in expr.finditer(masked):
            if "\n" not in m[0]:
                yield m.span()
    for start in _START.finditer(masked):
        a = start.start()
        num = _NUMBER.match(masked, a)
        end = num.end()
        if end > start.end():
            yield a, end
        # A million amount can be followed by its thousands component.
        pair = _SECOND.match(masked, end)
        ends = [end]
        if pair:
            ends.append(pair.end())
            yield a, pair.end()
        for e in ends:
            heads = [e]
            scale = _SUFFIX.match(masked, e)
            if scale:
                heads.append(scale.end())
                yield a, scale.end()
            tails = set(heads)
            for h in heads:
                currency = _RUB.match(masked, h)
                if currency:
                    yield a, currency.end()
                    tails.add(currency.end())
            for tail in tails:
                if masked[tail : tail + 1] == "." and _ABBR.search(masked[a:tail]):
                    yield a, tail + 1
                unit = _PAY.match(masked, tail)
                if unit and "\n" not in masked[a : unit.end()]:
                    yield a, unit.end()


class ExtendedPriceForms(PriceForms):
    """Keep ambiguous sentence punctuation and verbal rate endings as in v1."""

    split_spaced_plus = False

    def find(self, text):
        original = set(super().find(text))
        found = original.copy()
        for a, b in extra_spans(text):
            raw = text[a:b]
            if self.split_spaced_plus and re.search(r"\s\+", raw):
                continue
            if _VERBAL_UNIT.search(raw):
                continue
            if _SINGLE_INITIAL.search(raw) and not _SCALE_WITH_RUB.search(raw):
                continue
            if (a, b + 1) in original and text[b : b + 1] == "." and _ABBR.search(raw):
                continue
            found.add((a, b))
        return sorted(found)


class AttachedPriceForms(ExtendedPriceForms):
    """Experimental: only add a utilities suffix if '+' touches the amount."""

    split_spaced_plus = True


PAD, CLS, SEP = 0, 1, 2


def bpe(PRE):
    tok = ByteLevelBPETokenizer(
        str(PRE / "vocab.json"), str(PRE / "merges.txt"), trim_offsets=False
    )
    assert [tok.token_to_id(t) for t in ["<pad>", "<s>", "</s>"]] == [PAD, CLS, SEP]
    return tok


def build_doc(row, loc, tok, stats):
    """Keep offsets in the original Python string, including multi-byte ₽ and whitespace."""
    if not loc:
        return Document([], [])
    msgs = json.loads(row["payload"])
    lines = ["Категория: " + row["vertical"]]
    n = len(lines[0])
    shifts = []
    for msg in msgs:
        role = "Продавец: " if msg["side"] else "Покупатель: "
        shifts.append(n + 1 + len(role))
        lines.append(role + msg["text"])
        n += 1 + len(lines[-1])
    text = "\n".join(lines)
    pieces = []
    for t, a, b in loc:
        literal = msgs[t]["text"][a:b]
        assert not msgs[t]["side"] and text[shifts[t] + a : shifts[t] + b] == literal
        pieces.append((shifts[t] + a, shifts[t] + b, literal))
    enc = tok.encode(text, add_special_tokens=False)

    def align(ids, offsets):
        starts, ends = {}, {}
        for i, (left_pos, r) in enumerate(offsets):
            while left_pos < r and text[left_pos].isspace():
                left_pos += 1
            while r > left_pos and text[r - 1].isspace():
                r -= 1
            if left_pos < r:
                starts.setdefault(left_pos, i)
                ends[r] = i
        return starts, ends

    ids = enc.ids
    starts, ends = align(ids, enc.offsets)
    cuts = {a for a, _, _ in pieces if a not in starts} | {b for _, b, _ in pieces if b not in ends}
    if cuts:
        # Split only a token which crosses a proposed character boundary.
        stats["retokenized_chats"] += 1
        ids, offsets = [], []
        edges = sorted({0, *cuts, len(text)})
        for a, b in zip(edges, edges[1:]):
            part = tok.encode(text[a:b], add_special_tokens=False)
            ids.extend(part.ids)
            offsets.extend((a + i, a + j) for i, j in part.offsets)
        starts, ends = align(ids, offsets)
    size = WINDOW - 2
    step = size - OVERLAP
    windows = {}
    cand = []
    for a, b, raw in pieces:
        left_pos, r = starts[a], ends[b]
        assert 0 <= left_pos <= r < len(ids)
        first = max(0, (r - size + step) // step)
        last = min(left_pos // step, max(0, (len(ids) - size + step - 1) // step))
        assert last >= first
        index = max(
            range(first, last + 1), key=lambda j: min(left_pos - step * j, step * j + size - 1 - r)
        )
        off = index * step
        wi = windows.setdefault(off, len(windows))
        cand.append((wi, left_pos - off + 1, r - off + 1, raw))
    doc = Document([[CLS, *ids[off : off + size], SEP] for off in windows], cand)
    assert all(1 <= a <= b < len(doc.ids[w]) - 1 for w, a, b, _ in cand)
    stats["windows"] += len(doc.ids)
    stats["tokens"] += sum(map(len, doc.ids))
    return doc


def inputs(rows, pre, patterns, training=False):
    """Use only the buyer's literal offsets. Keep context from both speakers."""
    tok = bpe(pre)
    tiny = AutoTokenizer.from_pretrained(ASSETS / "boundary", local_files_only=True)
    stats = Counter()
    result = dict(ids=[], locations=[], docs=[], labels=[], stats=stats)
    for row in rows:
        loc = []
        forms = patterns[int(row["vertical"] == "Services")]
        doc = prepare(row, tiny, forms, loc)
        if not loc:
            continue
        if training:
            target = row["target"]
            pos = (
                [0]
                if target == "NONE"
                else [j + 1 for j, t in enumerate(doc.candidates) if t[-1] == target]
            )
            if not pos or row.get("skip"):
                continue
            result["labels"].append(pos)
        result["ids"].append(row["chat_id"])
        result["locations"].append(loc)
        result["docs"].append(build_doc(row, loc, tok, stats))
    return result


def inference_patterns():
    return [
        AttachedPriceForms(json.loads((ASSETS / (name + ".json")).read_bytes()))
        for name in ("base_forms", "services_forms")
    ]
