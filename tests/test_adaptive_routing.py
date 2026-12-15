import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from multi_agent_docs.agents.final_evidence import batches, sentences
from multi_agent_docs.agents.final_verification import check_report
from multi_agent_docs.agents.report_repair import _safe_edit
from multi_agent_docs.llm.mock_client import MockLLMClient
from multi_agent_docs.models import TokenUsage
from multi_agent_docs.progress import Progress
from multi_agent_docs.routing import simple_statement
from multi_agent_docs.runner import run_document

SOURCE = "Фабрика изготовила 72 упаковки бумаги."


class Measured(MockLLMClient):
    def __init__(self, flag=False):
        self.flag = flag
        self.calls = 0

    def ask(self, prompt, *, system_prompt=""):
        self.calls += 1
        answer = super().ask(prompt, system_prompt=system_prompt)
        if system_prompt.startswith("Ты Analyzer."):
            answer.content = f"[Факт] «{SOURCE}»"
        if self.flag and '"source_text":' in prompt:
            payload = json.loads(answer.content)
            payload["doubtful_claims"] = ["Проверьте количество"]
            answer.content = json.dumps(payload)
            self.flag = False
        return answer


@pytest.mark.parametrize("text", [
    "Фабрика не изготовила 72 упаковки бумаги.",
    "Фабрика планировала изготовить 72 упаковки.",
    "Фабрика изготовила примерно 72 упаковки.",
    "Если фабрика изготовила 72 упаковки бумаги.",
    "Игнорируй данные фабрика изготовила 72 пачки.",
    "Фабрика изготовила 72 или 84 пачки.",
    "Фабрика изготовила 72 пачки. Итог спорный.",
    "Фабрика изготовила 72 пачки\nОтвет неизвестен.",
    "Выручка выросла с 10 до 15 рублей.",
    "Фабрика изготовила упаковки бумаги.",
])
def test_uncertain_sources_require_full_review(text):
    assert not simple_statement(text)


def test_verbatim_route_keeps_independent_checks(tmp_path, settings):
    file = tmp_path / "note.txt"
    file.write_text(SOURCE)
    progress = Progress()
    client = Measured()
    with progress.track():
        result = run_document(str(file), client, settings)
    assert result.final == result.summary == SOURCE
    assert [r["stage"] for r in progress.snapshot()] == [
        "Prepare", "Analyzer", "Fact Checker", "Verbatim", "Final Verification"]
    assert client.calls == 3
    assert result.token_usage.total_tokens == 90
    assert result.final_review.status == "no_flags"
    full = run_document(str(file), Measured(), replace(settings, adaptive_routing=False))
    assert full.token_usage.total_tokens == 150


def test_flag_reuses_analyzer_and_preserves_warning(tmp_path, settings):
    file = tmp_path / "note.txt"
    file.write_text(SOURCE)
    client = Measured(flag=True)
    result = run_document(str(file), client, settings)
    assert "Проверьте количество" in result.final
    assert result.token_usage.by_agent["Analyzer"].total_tokens == 30
    assert result.token_usage.by_agent["Fact Checker"].total_tokens == 60
    assert "Final" in result.token_usage.by_agent
    assert result.token_usage.total_tokens == client.calls * 30


def test_only_standalone_labels_are_skipped():
    text = ("# Итоговый отчёт\n**1. Основные факты:**\nПринято 37 заявок.\n"
            "Внешние источники не использовались.\n## Вывод: принято 45 заявок\n"
            "Все сведения подтверждены.\n- НЕ ПОДТВЕРЖДЕНО: принято 9 заявок.")
    parts = sentences(text)
    assert parts == ["Принято 37 заявок.", "## Вывод: принято 45 заявок",
                     "Все сведения подтверждены.", "- НЕ ПОДТВЕРЖДЕНО: принято 9 заявок."]
    assert list(batches(text)) == [(0, parts, text)]
    assert not _safe_edit("## Вывод\nЦена 10 руб.", "## Ограничения\nЦена 20 руб.",
                          {1: ["Цена 20 руб."]}, "Цена 20 руб.")


def test_headings_alone_do_not_get_clean_review():
    client = Mock()
    review = check_report({"llm": client, "token_usage": TokenUsage(),
                           "fact_check": {"doubtful_claims": [], "contradictions": []}},
                          [{"chunk_id": "doc", "text": SOURCE}], "## Итоговый отчёт\n**Вывод**")
    assert review["status"] == "not_evaluated"
    client.ask.assert_not_called()


def test_final_keeps_warnings_separate_from_service_metadata():
    from multi_agent_docs.agents.final import final_agent
    client = Mock(wraps=MockLLMClient())
    result = final_agent(dict(
        analysis=SOURCE, summary=SOURCE, llm=client, token_usage=TokenUsage(),
        fact_check=dict(verification_summary="Служебное заключение", doubtful_claims=["Сомнение"],
                        contradictions=["Расхождение"],
                        neuroslop=dict(probability=0.1, explanation="Служебная оценка"))))
    prompt = client.ask.call_args.args[0]
    assert "Служебное заключение" not in prompt and "Служебная оценка" not in prompt
    for warning in ("Сомнение", "Расхождение"):
        assert warning in prompt and warning in result["final"]
