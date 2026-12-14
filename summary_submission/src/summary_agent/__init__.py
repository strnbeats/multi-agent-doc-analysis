"""Агент краткого содержания (summary) для учебного пайплайна анализа документов."""

from .agent import summarize
from .prompts import SYSTEM_PROMPT, USER_TEMPLATE, PROMPT_VARIANTS

__all__ = [
    "summarize",
    "SYSTEM_PROMPT",
    "USER_TEMPLATE",
    "PROMPT_VARIANTS",
]

__version__ = "1.0.0"
