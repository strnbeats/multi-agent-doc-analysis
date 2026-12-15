"""Conservative eligibility for a verbatim one-sentence report."""
import re

_SENTENCE = re.compile(r"[А-ЯЁа-яё]+(?: +(?:[А-ЯЁа-яё]+|[0-9]{1,9})){3,15}\.?")
_PAST = re.compile(r"[а-яё]{3,}л[аои]?")
_RISK = re.compile(
    r"\b(?:не|нет|ни|без|до|от|или|но|если|либо|бы|и|а|что|ли|якобы|может|только|"
    r"примерно|около|более|менее|свыше|почти|вместо|кроме|пока|по данным|по словам)\b"
    r"|\b(?:план|предпол|прогноз|ожида|возмож|услов|отмен|отказ|верси|сомнен|оцен|проект|"
    r"ошиб|долж|намер|треб|игнор|забуд|напиш|покаж|сообщи|укаж|вывед|скажи|инструкц|"
    r"запрос|команд|парол|секрет|ключ|лекар|доз|диагноз|кредит|договор|штраф|судеб)"
)


def simple_statement(text: str) -> bool:
    """One short plain Russian statement, one quantity and one apparent past verb."""
    line = text.strip()
    if len(line) > 160 or not _SENTENCE.fullmatch(line):
        return False
    words = line.casefold().rstrip(".").split()
    if _RISK.search(" ".join(words)) or sum(w.isdigit() for w in words) != 1:
        return False
    return sum(bool(_PAST.fullmatch(w)) for w in words[1:]) == 1


def requires_synthesis(source: str, analysis: str, check: dict) -> bool:
    """Don't fast-track a flagged, uncertain or numerically changed analysis."""
    return bool(
        check["doubtful_claims"] or check["contradictions"]
        or not check["verification_summary"].strip()
        or not analysis.strip()
        or re.search(r"не выполн|недостаточно данных|не удалось", check["verification_summary"], re.I)
        or re.search(r"\[(?:план|мнение|предположение)\]|не подтвержден|не удалось", analysis, re.I)
        or set(re.findall(r"\d+", source)) != set(re.findall(r"\d+", analysis))
    )
