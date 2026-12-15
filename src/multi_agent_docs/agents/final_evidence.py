"""Локальный подбор исходных фрагментов без дополнительных запросов к LLM."""
from __future__ import annotations

import re
from collections import defaultdict
from math import log

from .final_facts import canonical, stem, tokens, values

CLAIMS_PER_BATCH = 24
MAX_BATCHES = 4
MAX_CLAIMS = CLAIMS_PER_BATCH * MAX_BATCHES
_STOP_WORDS = {
    "на", "по", "за", "не", "из", "от", "до", "что", "для", "как", "под",
    "или", "при", "это", "так", "но", "со", "во", "об", "его", "она", "они",
}


# Only standalone labels. A heading containing a claim stays in the review.
_LABELS = {
    "итоговый отчет", "итоговый результат анализа", "итоговый результат анализа документа",
    "итоговый отчет по документу", "аналитический отчет", "тема", "сводка",
    "сводка содержания", "краткое содержание", "ключевые факты", "основные факты",
    "подтвержденные факты", "анализ содержания", "вывод", "выводы", "ограничения",
    "ограничения проверки", "ограничения и неопределенность",
    "ограничения проверки и неопределенность", "замечания и противоречия",
    "обязательные замечания fact checker", "неподтвержденные и сомнительные утверждения",
    "обнаруженные противоречия", "сомнительные и неподтвержденные утверждения",
}
_SERVICE = {
    "проверка основана только на предоставленном тексте.",
    "внешние источники не использовались.",
    "внутренняя проверка не доказывает истинность документа во внешнем мире.",
}


def is_label(line: str) -> bool:
    raw = line.strip()
    if not raw:
        return False
    label = re.sub(r"^#{1,6}\s+", "", raw).strip("*_ ").rstrip(":").strip("*_ ")
    label = re.sub(r"^\d{1,2}[.)]\s+", "", label).casefold().replace("ё", "е")
    return (label in _LABELS
            or raw.casefold() in _SERVICE or raw in {"---", "***", "___"})


def report_body(text: str) -> str:
    return "".join(line for line in text.splitlines(keepends=True) if not is_label(line)).strip()


def sentences(text):
    """Сохраняем исходную формулировку каждой самостоятельно проверяемой части."""
    text = report_body(text)
    parts = re.split(
        r"(?<!\bтыс\.)(?<!\bруб\.)(?<!\bг\.)(?<!\bкв\.)(?<!\bкуб\.)(?<!\bп\.)"
        r"(?<=[.!?])\s+|(?<=\bг\.)\s+(?=[А-ЯЁ][а-яё]+\s+[а-яё])|[\n;]+|,\s+(?=(?:а|но|тогда как|при этом|зато|и)\s+)"
        r"|\s+(?=и\s+(?:[А-ЯЁ][а-яё]+\s+[а-яё]+(?:л[аи]?|ет|ют|ны)\b|\d+\s+[^\W\d_]+))", text,
    )
    return [s.strip() for s in parts if s.strip()]


def batches(report):
    claims = sentences(report)
    for start in range(0, min(len(claims), MAX_CLAIMS), CLAIMS_PER_BATCH):
        group = claims[start:start+CLAIMS_PER_BATCH]
        yield start, group, report if len(claims) <= CLAIMS_PER_BATCH else "\n".join(group)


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


def _fields(text):
    """Явные пары «название поля: значение», без догадок о произвольной прозе."""
    for sentence in sentences(text):
        key, sep, value = sentence.strip(" -*").rstrip(".").partition(":")
        key = " ".join(key.casefold().split())
        if key == "не подтверждено" or not any(c.isalpha() for c in key):
            continue
        if re.search(r"\d$",key) and re.match(r"\d\d\b",value):
            continue
        if sep and value.strip() and len(key) <= 100 and not value.startswith("//"):
            yield key, value.strip()


def field_conflicts(report, sources):
    """Подстраховка для одноимённых полей, в том числе в удалённых разделах."""
    reported = defaultdict(set)
    for key, value in _fields(report):
        reported[key].add(value)
    if not reported:
        return
    found = defaultdict(dict)
    for chunk in sources:
        for key, value in _fields(chunk["text"]):
            if key in reported:
                found[key].setdefault(value, chunk["chunk_id"])
    for key, reported_values in reported.items():
        if len({canonical(v) for v in reported_values}) > 1:
            yield f"Разные значения поля «{key}» в отчёте: {', '.join(sorted(reported_values))}."
        evidence = found[key]
        versions_seen = {canonical(v) for v in evidence}
        if len(versions_seen) > 1 and versions_seen - {canonical(v) for v in reported_values}:
            versions = ", ".join(f"[{chunk}] {value}" for value, chunk in list(evidence.items())[:3])
            yield f"Проверьте контекст поля «{key}»: в источнике встречаются разные значения: {versions}."


_OPPOSITES = (
    (r"больше|выше|более|превышает", r"меньше|ниже|менее"),
    (r"раньше|ранее|до", r"позже|позднее|после"),
    (r"вырос\w*|рост|увелич\w*", r"упал\w*|сниж\w*|сократ\w*"),
    (r"утр\w*|рассвет\w*", r"вечер\w*|закат\w*"),
    (r"восток\w*|восточ\w*", r"запад\w*"),
    (r"север\w*", r"юг\w*|южн\w*"),
    (r"разреш\w*|допускается", r"запрещ\w*"),
)
_PERIOD = re.compile(
    r"январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|"
    r"сентябр\w*|октябр\w*|ноябр\w*|декабр\w*|день|недел\w*|месяц\w*|квартал\w*|год\w*"
)
UNRELATED = "цитата не обосновывает утверждение"
MISMATCH = "расхождение с приведённой цитатой"
_CONDITION = r"\b(?:только|при условии|если|кроме|за исключением|при наличии|при предъявлении|при заказе|после регистрации|после обработки)\b"
_MODAL = r"\b(?:планиру\w*|обсужда\w*|ожида\w*|возможно|может|предпол\w*|рассматрива\w*|допускает|возможен|вероятно|прогноз\w*)\b"
_CAUSE = r"\b(?:благодаря|вследствие|из-за|поэтому|вызва\w*|причин\w*|привел\w* к)\b"


def is_count(word):
    return any(c.isdigit() for c in word)


def literal_disagreement(claim, quote):
    """Почти дословная подмена. Само расхождение ещё не опровергает отчёт."""
    left, right = tokens(claim), tokens(quote)
    if not left or not right or left == right:
        return False
    if ("не" in left) != ("не" in right) and (
            [stem(x)[:6] for x in left if x != "не"] == [stem(x)[:6] for x in right if x != "не"]):
        return True
    if len(left) != len(right):
        return False
    changes = [(a, b) for a, b in zip(left, right) if stem(a) != stem(b)]
    if not changes:
        return False
    if all(is_count(a) and is_count(b) for a, b in changes):
        return True
    # При замене числа часто меняется падеж следующего существительного.
    if len(changes) == 2:
        for i, (a, b) in enumerate(zip(left[:-1], right[:-1])):
            if (is_count(a) and is_count(b) and a != b and changes[0] == (a, b)
                    and changes[1] == (left[i+1], right[i+1])
                    and len(left[i+1]) >= 5 and left[i+1][:4] == right[i+1][:4]):
                return True
    if len(changes) != 1 or len(left) < 2:
        return False
    a, b = changes[0]
    if _PERIOD.fullmatch(a) and _PERIOD.fullmatch(b):
        return True
    for positive, negative in _OPPOSITES:
        if ((re.fullmatch(positive, a) and re.fullmatch(negative, b))
                or (re.fullmatch(positive, b) and re.fullmatch(negative, a))):
            return True
    # В начале предложения заглавная буква не является признаком имени.
    opening = claim.split()
    full_name = (len(left) >= 3 and len(opening) > 1 and left[1] == right[1]
                 and re.match(r"[А-ЯЁ]", opening[1]))
    if a == left[0] and not (full_name or opening[0].isupper() or quote.split()[0].isupper()):
        return False
    return all(word in {w.casefold().replace("ё", "е") for w in re.findall(r"\b[А-ЯЁA-Z]\w*", text)}
               for word, text in ((a, claim), (b, quote)))


def support_problem(claim, quotes, reason):
    """Дословность проверяется отдельно. Здесь отсеиваем слабые обоснования supported."""
    proof = " ".join(quotes)
    if tokens(claim) == tokens(proof):
        return ""
    if len(quotes) == 1 and literal_disagreement(claim, proof):
        return MISMATCH
    left, right = canonical(claim), canonical(proof)
    # Объяснение модели о связи событий не заменяет основание в самой цитате.
    temporal = re.search(r"\b(?:после|вслед за|одновременно|совпал[аои]? с|коррелир\w*)\b", right)
    causal = r"\b(?:вызва\w*|устрани\w*|обуслов\w*|повлек\w*|обеспечил\w*|привел\w* к|повлиял\w*)\b"
    if (temporal and (re.search(_CAUSE, left) or re.search(causal, left))
            and not (re.search(_CAUSE, right) or re.search(causal, right))
            and not re.search(_MODAL, left)):
        return "временная связь в цитате не доказывает причинность"
    facts, cited = _terms(claim), _terms(proof)
    shared = facts & cited
    # Для смыслового вывода требуем пояснение, связывающее обе формулировки.
    explanation = _terms(reason)
    explained = bool(explanation & facts and explanation & cited and len(explanation) >= 3)
    if explained:
        return ""
    # Одно общее слово в двух разных контекстах или общее число без
    # предмета измерения не подтверждает связь цитаты с утверждением.
    overlap = {w for w in shared if w.isalpha()}
    if not shared or (len(quotes) == 1 and (
            not overlap or len(tokens(proof)) == 1 or (len(overlap) == 1 and len(cited - shared) > 5 and len(facts - shared) > 2))):
        return UNRELATED
    if re.search(_MODAL, right) and not re.search(_MODAL, left):
        return "не подтверждена степень уверенности"
    if re.search(_CONDITION, right) and not re.search(_CONDITION, left):
        return "возможна потеря существенной оговорки"
    if re.search(_CAUSE, left) and not re.search(_CAUSE, right):
        return "источник не обосновывает причинную связь"
    if re.search(r"\bне\b", left) and not re.search(r"\bне\b", right):
        return "в цитате отсутствует отрицание, необходима проверка смысла"
    reported, cited_values = values(claim), values(proof)
    if set(reported) - set(cited_values):
        # Для двух распределённых слагаемых или множителей допускаем
        # проверяемый целочисленный итог при положительном вердикте модели.
        if (len(quotes) == 2 and len(reported) == 1 and len(cited_values) == 2 and overlap
                and all(len(values(quote)) == 1 for quote in quotes)
                and re.search(r"\b(?:всего|итого|суммарно)\b", left)
                and all(v.isdecimal() and len(v) < 20 for v in reported+cited_values)):
            a, b = map(int, cited_values)
            if int(reported[0]) in {a+b, a*b}:
                return ""
        if not cited_values:
            return UNRELATED
        return "значения не следуют из цитаты без дополнительного обоснования"
    if len(quotes) == 1 and len(overlap) == 1 and len(facts - shared) > 1:
        extra = shared - {"~" + x[:4] for x in overlap}
        if not (set(values(claim)) & set(values(proof)) or any(w.startswith("~") for w in extra)):
            return UNRELATED
    return ""


INDICATOR = re.compile(
    r"\b(?:оклад|стоимость|срок|дата|лимит|бюджет|итог|цена|тариф|доля|объем|количество|"
    r"масса|длина|ширина|высота|площадь|температура|расстояние|широта|долгота|"
    r"уровень|размер|тираж|сумма|ставка|показатель|составляет|равен|равна)\b", re.IGNORECASE,
)


def competing_values(report, sources):
    """Ищем альтернативу одиночной величине с тем же предметом и размерностью.

    Не объединяем показатели разных периодов, диапазоны и перечни с несколькими
    числами. Наличие другой версии требует ручной сверки контекста.
    """
    def measurements(text):
        for part in sentences(text):
            if ":" in part or len(part) > 400:
                continue
            words = tokens(part)
            numbers = [w for w in words if any(c.isdigit() for c in w)]
            if len(numbers) != 1:
                continue
            value, = numbers
            unit = re.sub(r"[+\d.-]", "", value)
            # Короткие обозначения и имена могут различать одноимённые показатели.
            labels = frozenset(re.findall(r"\b[А-ЯЁA-Z](?:[А-ЯЁA-Z]+|[а-яёa-z]*)\b", part[1:]))
            topic = {stem(w) for w in words if len(w) >= 4 and w.isalpha()} - _STOP_WORDS
            if len(topic) >= 2 and (unit or words.index(value) >= 2):
                yield value, (unit, labels), topic, part

    # Отдельные события с одним действующим лицом могут быть совместимы
    # (например, две поставки). Сопоставляем лишь значения показателя.
    queries = [item for item in measurements(report)
               if INDICATOR.search(item[3].replace("ё", "е"))][:MAX_CLAIMS]
    if not queries:
        return
    matches = defaultdict(dict)
    for chunk in sources:
        for value, unit, topic, part in measurements(chunk["text"]):
            for i, (expected, dimension, subject, _) in enumerate(queries):
                if dimension == unit and len(topic & subject) >= 2:
                    matches[i].setdefault(value == expected, (chunk["chunk_id"], part, topic & subject))
    for i, hits in matches.items():
        if True in hits and False in hits:
            a, b = hits[True], hits[False]
            if len(a[2] & b[2]) >= 2:
                yield (f"Проверьте разные значения для «{queries[i][3]}»: "
                       f"[{a[0]}] «{a[1]}», [{b[0]}] «{b[1]}».")


def opposite_claims(report):
    """Проверка явного противопоставления в том числе через границу пакетов."""
    known = {}
    for number, line in enumerate(sentences(report)[:MAX_CLAIMS], 1):
        words = tokens(line)
        if words.count("не") > 1 or line.startswith(("#", "- НЕ ПОДТВЕРЖДЕНО:")):
            continue
        key = tuple(w for w in words if w != "не")
        if len(key) < 2:
            continue
        negative = "не" in words
        if (key, not negative) in known:
            first, earlier = known[key, not negative]
            yield f"№{first} «{earlier}» и №{number} «{line}» — противоположные утверждения отчёта."
        known.setdefault((key, negative), (number, line))
