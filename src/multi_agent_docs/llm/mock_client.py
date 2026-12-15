import json
import re

from ..models import LLMAnswer, TokenCount


class MockLLMClient:
    """Детерминированная локальная замена GigaChat для тестового API."""

    def count_tokens(self, text: str) -> int:
        """Приблизительно посчитать токены без сетевого запроса."""
        return max(1, len(text.split()))

    def ask(self, prompt: str, *, system_prompt: str = "") -> LLMAnswer:
        """Вернуть предсказуемый ответ подходящего для агента формата."""
        usage = TokenCount(input_tokens=20, output_tokens=10, total_tokens=30)
        if "Верни только JSON" in prompt or "Исправь ответ" in prompt:
            checks = {}
            counts = re.findall(r"Начала предложений для сверки \((\d{1,2})\)", prompt)
            source = re.search(r"ИСХОДНЫЙ ТЕКСТ:\n\[([^\n]+)\]\n\s*([^\n]+)", prompt)
            if counts and source and "verification_performed" in system_prompt:
                # Синтетическое покрытие для тестирования протокола, без оценки смысла.
                anchors = prompt.rsplit("Начала предложений для сверки (", 1)[-1].splitlines()[1:]
                document = prompt.split("ИТОГОВЫЙ ОТЧЁТ:", 1)[0]
                checks["checks"] = []
                for i, anchor in enumerate(anchors[:int(counts[-1])], 1):
                    prefix = anchor.partition(". ")[2]
                    quote = prefix if prefix and prefix in document else source[2][:40]
                    citation = {"chunk_id": source[1], "quote": quote}
                    checks["checks"].append({
                        "claim": i, "verdict": "supported", "evidence": [citation],
                        "reason": f"Тестовое сопоставление фразы «{prefix}» и текста «{quote}»",
                    })
            content = json.dumps(
                {
                    **({"verification_performed": True} if "verification_performed" in system_prompt else {}),
                    **checks,
                    "verification_summary": "Mock-проверка завершена",
                    "doubtful_claims": [],
                    "contradictions": [],
                    "neuroslop": {
                        "probability": 0.15,
                        "explanation": "Тестовая эвристическая оценка",
                    },
                },
                ensure_ascii=False,
            )
        elif "итоговый результат" in prompt.lower():
            content = "Итоговый mock-результат анализа."
        elif "краткое содержание" in prompt.lower() or "сожми" in prompt.lower():
            content = "Краткое mock-содержание документа."
        elif "объедини" in prompt.lower() or "сведи" in prompt.lower():
            content = "Объединённый mock-результат."
        else:
            content = "Mock-анализ документа без обращения к GigaChat."
        return LLMAnswer(content=content, usage=usage)
