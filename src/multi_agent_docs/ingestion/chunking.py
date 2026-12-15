import re
from typing import List, Tuple

from ..errors import DocumentTooLargeError
from ..llm.client import LLMClient


def _rough_blocks(text: str, chars: int = 24_000) -> List[str]:
    """Разделить текст на безопасные блоки для token-count API."""
    return [text[index : index + chars] for index in range(0, len(text), chars)]


def count_document_tokens(text: str, llm: LLMClient, maximum: int) -> int:
    """Посчитать токены блоками и сразу остановиться при превышении лимита."""
    total = 0
    for block in _rough_blocks(text):
        total += llm.count_tokens(block)
        if total > maximum:
            raise DocumentTooLargeError(
                f"Документ превышает лимит {maximum} токенов"
            )
    return total


def _boundary(value: str, limit: int, *, shrink: bool = False) -> int:
    """При переполнении выбираем ближайшую к середине естественную границу."""
    target = max(1, limit // 2) if shrink else limit
    for pattern in (r"\n+", r"(?<=[.!?])\s+", r"\s+"):
        ends = [m.end() for m in re.finditer(pattern, value[:limit])
                if m.start() > 0 and (not shrink or m.end() < limit)]
        if ends:
            return min(ends, key=lambda end: abs(end - target))
    return target


def _overlap(value: str, limit: int) -> str:
    """Повторять только целые строки или предложения в пределах резерва."""
    if not limit:
        return ""
    tail = value[-limit - 1:]
    match = re.search(r"\n+|(?<=[.!?])\s+", tail)
    return tail[match.end():] if match else ""


def split_document(
    text: str,
    llm: LLMClient,
    target_tokens: int,
    overlap_tokens: int,
) -> List[Tuple[str, int]]:
    """Учитывать структуру текста при первом разрезе и уточнении по токенам."""
    if not 0 <= overlap_tokens < target_tokens:
        raise ValueError("Некорректный размер фрагмента или перекрытия")
    width = target_tokens * 3
    chunks: List[Tuple[str, int]] = []
    pos = 0
    prefix = ""
    while pos < len(text):
        # Префикс не должен вытеснить первую целую запись новой части.
        window = text[pos:pos + width + 1]
        cut = len(window) if len(window) <= width else _boundary(window, width)
        body = window[:cut].strip()
        if not body:
            pos += cut
            continue
        value = (prefix + body).strip()
        tokens = llm.count_tokens(value)
        if tokens > target_tokens and prefix:
            value = body
            tokens = llm.count_tokens(value)
        while tokens > target_tokens:
            if len(body) == 1:
                raise DocumentTooLargeError("Символ превышает лимит фрагмента")
            cut = _boundary(window, len(window[:cut].rstrip()), shrink=True)
            body = window[:cut].strip()
            if not body:
                break
            value = body
            tokens = llm.count_tokens(value)
        pos += cut
        if body:
            chunks.append((value, tokens))
            prefix = _overlap(window[:cut], overlap_tokens * 3)
    return chunks
