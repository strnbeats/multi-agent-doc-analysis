from typing import TypedDict

from gigachat.models import Messages

from ...llm.client import LLMClient
from ...models import TokenUsage


class AnalyzerState(TypedDict, total=False):
    """Данные одного фрагмента, невидимые другим узлам внешнего графа."""
    text: str
    llm: LLMClient
    token_usage: TokenUsage
    messages: list[Messages]
    analysis: str
    errors: list[str]
    refined: bool
