"""Единственный инструмент Analyzer. Источник подставляет узел, а не модель."""
import re

from gigachat.models import Function

VERIFY = Function(
    name="verify_quotes",
    description="Проверить список дословных цитат перед составлением анализа.",
    parameters={"type": "object", "required": ["quotes"], "properties": {
        "quotes": {"type": "array", "items": {"type": "string"},
                   "description": "Непрерывные выдержки из документа без внешних кавычек"}
    }},
)

QUOTES = re.compile(r'«((?:[^«»]|«[^«»]*»)*)»|"([^"]*)"|„([^“]*)“|“([^”]*)”')


def verify_quotes(source, quotes):
    """Вернуть результат строгого сравнения для каждой цитаты в порядке запроса."""
    if not isinstance(quotes, list) or not all(isinstance(q, str) for q in quotes):
        return {"error": "Ожидается список строк quotes"}
    return {"matches": [bool(q.strip()) and q in source for q in quotes]}


def invalid_quotes(source, text):
    """Найти неподтверждённые выдержки независимо от выбора инструмента моделью."""
    quotes = [next(x for x in m.groups() if x is not None) for m in QUOTES.finditer(text)]
    return [q for q, valid in zip(quotes, verify_quotes(source, quotes)["matches"]) if not valid]
