"""Локальный подбор исходных фрагментов без дополнительных запросов к LLM."""
from __future__ import annotations

import re
from collections import defaultdict
from math import log

from .final_facts import stem, tokens

CLAIMS_PER_BATCH = 24
MAX_BATCHES = 4
MAX_CLAIMS = CLAIMS_PER_BATCH * MAX_BATCHES
_STOP_WORDS = {
    "на", "по", "за", "не", "из", "от", "до", "что", "для", "как", "под",
    "или", "при", "это", "так", "но", "со", "во", "об", "его", "она", "они",
}


def sentences(text):
    """Сохраняем исходную формулировку каждой самостоятельно проверяемой части."""
    parts = re.split(
        r"(?<!\bтыс\.)(?<!\bруб\.)(?<!\bг\.)(?<!\bкв\.)(?<!\bкуб\.)(?<!\bп\.)"
        r"(?<=[.!?])\s+|(?<=\bг\.)\s+(?=[А-ЯЁ][а-яё]+\s+[а-яё])|[\n;]+|,\s+(?=(?:а|но|тогда как|при этом|зато|и)\s+)"
        r"|\s+(?=и\s+(?:[А-ЯЁ][а-яё]+\s+[а-яё]+(?:л[аи]?|ет|ют|ны)\b|\d+\s+[^\W\d_]+))", text,
    )
    return [s.strip() for s in parts if s.strip()]


def _terms(text):
    words = {stem(w) for w in tokens(text) if len(w) > 1 or w.isdigit()} - _STOP_WORDS
    # Слабая символьная связь между производными и разными формами слова.
    return words | {"~" + w[:4] for w in words if len(w) >= 4 and w.isalpha()}


def _rank_pair(candidates, words, terms, negated, postings):
    weights = {
        w: 1 + log((1 + len(terms)) / (1 + len(postings[w])))
        for w in words
    }

    def score(i):
        return sum(weights[w] for w in sorted(words & terms[i]))

    best = max(candidates, key=lambda i: (score(i), -i))
    # Перекрытия и повторные публикации одной версии не должны вытеснять
    # уточнение суммы, отрицание или продолжение из другой части текста.
    alternatives = [
        i for i in candidates
        if terms[i] != terms[best] or (i in negated) != (best in negated)
    ]

    def extra_score(i):
        matched = words & terms[i]
        # При поиске альтернативы повтор уже известного числа не должен
        # весить больше совпадения темы с новым значением.
        repeated = {w for w in matched & terms[best] if w[0].isdigit()}
        new = matched - terms[best]
        weight = sum(weights[w] for w in sorted(matched - repeated))
        polarity = (i in negated) != (best in negated)
        alternative = any(w[0].isdigit() for w in terms[i] - terms[best])
        # Другая величина на той же теме предпочтительнее фоновой ссылки
        # с одним новым словом. Приоритет получают и явные ограничения данных.
        score = weight + sum(weights[w] for w in sorted(new))
        common = {w.lstrip("~")[:4] for w in (matched & terms[best]) - repeated}
        counter = (alternative or polarity) and len(common) >= 2
        if _LIMITATION in terms[i]:
            score *= 2
        return counter, score, polarity or alternative, abs(i - best), -i

    other = max(alternatives, key=extra_score, default=None)
    if other is not None:
        counter = extra_score(other)[0]
        # Одно фоновое совпадение при точном основном результате обычно шум.
        roots = {w.lstrip("~")[:4] for w in words & terms[other]}
        units = {re.sub(r"^[+-]?[\d.]+", "", w) for w in words if re.match(r"[+-]?\d", w)} - {""}
        different_value = any(re.sub(r"^[+-]?[\d.]+", "", w) in units for w in terms[other] - terms[best])
        qualification = _LIMITATION in terms[other] or stem("только") in terms[other]
        if not (counter or different_value or qualification) and len(roots) < 2:
            other = None
    return best, other


_LIMITATION = "!limit"
_MISSING = re.compile(
    r"\b(?:не (?:указан|приведен|известен|опубликован|зафиксирован)\w*|пропущен\w*|"
    r"без (?:разбивки|указания|числа|учета)|(?:данных|сведений|информации) [^.!?]{0,40}\bнет|"
    r"нет (?:данных|сведений|информации|указания)|представлен\w* только)\b", re.IGNORECASE,
)


class EvidenceIndex:
    """Один индекс на набор фрагментов, в том числе для последующих правок."""

    def __init__(self, chunks, budget: int | None = None):
        self.chunks = chunks
        self.terms = {}
        self.negated = set()
        self.scales = set()
        self.postings = defaultdict(set)
        self.limitations = set()
        for i, chunk in enumerate(chunks):
            if budget is not None and not 0 < chunk["token_count"] <= budget:
                continue
            text = chunk["text"]
            if not text.strip() or not chunk["chunk_id"].strip():
                continue
            terms = _terms(text)
            if re.search(r"\b(?:тыс\w*|млрд|млн|трлн|миллион\w*|миллиард\w*|триллион\w*)\b", text, re.IGNORECASE):
                self.scales.add(i)
            if _MISSING.search(text):
                terms.add(_LIMITATION)
                self.limitations.add(i)
            if re.search(r"\bне\b", text, re.IGNORECASE):
                self.negated.add(i)
            self.terms[i] = terms
            for word in terms:
                self.postings[word].add(i)

    def candidates(self, words):
        anchors = {w for w in words if any(c.isalpha() for c in w)} or words
        found = set().union(*(self.postings.get(w, ()) for w in anchors))
        if not found and self.scales:
            found = self.scales & set().union(*(self.postings.get(w, ()) for w in words if w.isdigit()))
        return found

    def pairs(self, queries):
        terms, negated, postings = self.terms, self.negated, self.postings
        limitations = self.limitations
        pairs = []
        for number, words in enumerate(queries, 1):
            candidates = self.candidates(words)
            # При отсутствии надёжной привязки оставляем место для явной
            # оговорки о неполноте данных, необходимых для вычисления.
            quantitative = any(w[0].isdigit() or w.startswith(("дол", "средн", "половин", "один")) for w in words)
            fallback = next(iter(limitations)) if quantitative and len(limitations) == 1 else None
            if not candidates:
                if fallback is not None:
                    pairs.append((number, fallback, None))
                continue
            best, other = _rank_pair(candidates, words, terms, negated, postings)
            if fallback is not None and best != fallback:
                common = terms[best] & words
                if len({w.lstrip("~")[:4] for w in common}) == 1 or not any(
                        w.isalpha() and len(w)>=4 for w in common):
                    other = fallback
            pairs.append((number, best, other))

        return pairs


def select_sources(chunks, report, budget, *, index=None):
    """Покрыть разные утверждения, затем искать другие версии и соседний контекст."""
    if budget <= 0:
        return [], ""
    if index is None:
        index = EvidenceIndex(chunks, budget)
    terms = index.terms
    pairs = index.pairs(_terms(s) for s in sentences(report)[:MAX_CLAIMS])
    links = defaultdict(set)
    # Резерв на метки фрагментов ограничивает даже выборку однословных чанков.
    limit = min(64, max(4, 2 * len(pairs) + 2))

    def include(i, number):
        nonlocal budget
        if i not in terms:
            return
        if i not in links:
            cost = chunks[i]["token_count"]
            if cost > budget or len(links) >= limit:
                return
            budget -= cost
        links[i].add(number)

    for number, best, _ in pairs:
        include(best, number)
    for number, _, other in pairs:
        include(other, number)
    direct = {i: ids.copy() for i, ids in links.items()}
    for i, numbers in direct.items():
        for neighbor in (i - 1, i + 1):
            if neighbor not in terms:
                continue
            context = chunks[neighbor]["text"].strip()
            continuation = (not chunks[i]["text"].rstrip().endswith((".", "!", "?"))
                            or context[:1].islower()
                            or re.match(r"(при|если|но|только|кроме|однако|за исключением)\b", context, re.IGNORECASE))
            if continuation:
                for number in sorted(numbers):
                    include(neighbor, number)

    selected = []
    references = []
    for i in sorted(links):
        chunk = chunks[i]
        key = chunk["chunk_id"]
        selected.append({"chunk_id": key, "text": chunk["text"]})
        references.append(f"{key} — предложения {', '.join(map(str, sorted(links[i])))}")
    return selected, ". ".join(references)
