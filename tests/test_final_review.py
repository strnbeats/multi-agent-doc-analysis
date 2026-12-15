from dataclasses import replace
from pathlib import Path
import time
import json
import pytest

from fastapi.testclient import TestClient

from multi_agent_docs.api_schemas import AnalysisResults
from multi_agent_docs.bootstrap import create_analysis_service
from multi_agent_docs.database.db import Database
from multi_agent_docs.database.repository import DocumentRepository
from multi_agent_docs.errors import LLMError
from multi_agent_docs.llm.mock_client import MockLLMClient
from multi_agent_docs.main import app
from multi_agent_docs.runner import run_document


def test_short_pipeline_returns_final_review(tmp_path: Path, settings):
    path = tmp_path / "document.txt"
    path.write_text("Строительство дома занимает 30 дней.", encoding="utf-8")

    result = run_document(str(path), MockLLMClient(), settings)

    assert result.final_review is not None
    assert result.final_review.verification_summary == "Mock-проверка завершена"
    assert result.final_review.doubtful_claims == []
    assert result.final_review.contradictions == []
    assert result.final_review.status == "no_flags"
    assert result.token_usage.by_agent["Final Verification"].total_tokens == 30
    assert "verification_performed" not in result.final_review.model_dump()


@pytest.mark.parametrize("budget, status", [(100, "no_flags"), (13, "needs_review"), (1, "not_evaluated")])
def test_multi_chunk_review_uses_original_sources(tmp_path: Path, settings, budget, status):
    class RecordingLLM(MockLLMClient):
        prompts = []

        def ask(self, prompt, *, system_prompt=""):
            self.prompts.append(prompt)
            answer = super().ask(prompt, system_prompt=system_prompt)
            if "Сформируй итоговый результат" in prompt:
                answer.content = "Иванов доставил 30 кг."
            return answer

    path = tmp_path / "large.txt"
    source = "Иванов доставил 30 кг.\n\nВстреча в понедельник.\n\nИванов доставил 40 кг."
    path.write_text(source, encoding="utf-8")
    chunk_settings = replace(settings, chunk_target_tokens=8, chunk_overlap_tokens=0,
                             final_review_context_tokens=4096 + budget)
    llm = RecordingLLM()
    result = run_document(str(path), llm, chunk_settings)
    assert result.final_review.status == status
    assert result.token_usage.total_tokens == len(llm.prompts) * 30
    if status == "not_evaluated":
        assert "Final Verification" not in result.token_usage.by_agent
        return
    assert result.token_usage.by_agent["Final Verification"].total_tokens == 30
    prompt = llm.prompts[-1]
    assert result.final in prompt and result.analysis not in prompt
    if status == "no_flags":
        assert source in prompt
    else:
        assert "Встреча" not in prompt
        assert "30 кг" in prompt and "40 кг" in prompt
        for key in ("chunk_0001", "chunk_0003"):
            assert key in prompt and key in result.final_review.doubtful_claims[0]


@pytest.mark.parametrize("performed, repair", [
    (False, False), ("true", False), (1, False), (None, False),
    (None, True), (False, True),
])
def test_unconfirmed_review_cannot_be_promoted(tmp_path, settings, performed, repair):
    class UnconfirmedLLM(MockLLMClient):
        def ask(self, prompt, *, system_prompt=""):
            answer = super().ask(prompt, system_prompt=system_prompt)
            if "Исправь ответ" in prompt:
                payload = json.loads(answer.content)
                payload["verification_performed"] = True
            elif "Итоговый mock-результат" in prompt:
                payload = json.loads(answer.content)
                payload["verification_summary"] = "Проверка не выполнена, данных недостаточно"
                if performed is None:
                    payload.pop("verification_performed", None)
                else:
                    payload["verification_performed"] = performed
                if repair:
                    del payload["contradictions"]
            else:
                return answer
            answer.content = json.dumps(payload)
            return answer

    path = tmp_path / "report.txt"
    path.write_text("Документ", encoding="utf-8")
    result = run_document(str(path), UnconfirmedLLM(), settings)
    assert result.final and result.fact_check.verification_summary == "Mock-проверка завершена"
    assert result.final_review.status == "not_evaluated"
    assert result.final_review.verification_summary
    assert result.token_usage.by_agent["Final Verification"].total_tokens == (60 if repair else 30)


@pytest.mark.parametrize("repaired", [True, False])
def test_final_review_requires_explicit_lists(tmp_path, settings, repaired):
    class IncompleteLLM(MockLLMClient):
        def ask(self, prompt, *, system_prompt=""):
            answer = super().ask(prompt, system_prompt=system_prompt)
            repair = "Исправь ответ" in prompt
            if "Верни только JSON" in prompt or (repair and not repaired):
                payload = json.loads(answer.content)
                payload["verification_summary"] = "Проверка не выполнена, данных недостаточно"
                del payload["contradictions" if repair else "doubtful_claims"]
                answer.content = json.dumps(payload)
            return answer

    path = tmp_path / "report.txt"
    path.write_text("Документ", encoding="utf-8")
    result = run_document(str(path), IncompleteLLM(), settings)
    assert result.final and result.fact_check.doubtful_claims == []
    assert result.token_usage.by_agent["Fact Checker"].total_tokens == 30
    assert result.token_usage.by_agent["Final Verification"].total_tokens == 60
    # Восстановление пропущенного списка не доказывает, что сверка состоялась.
    assert result.final_review.status == "not_evaluated"
    assert result.final_review.verification_summary


@pytest.mark.parametrize("field", ["doubtful_claims", "contradictions"])
@pytest.mark.parametrize("change", ["drop", "move", "keep"])
def test_json_repair_preserves_review_flags(tmp_path, settings, field, change):
    warning = "Число 220 отсутствует в источнике"
    other = "contradictions" if field == "doubtful_claims" else "doubtful_claims"

    class IncompleteLLM(MockLLMClient):
        def ask(self, prompt, *, system_prompt=""):
            answer = super().ask(prompt, system_prompt=system_prompt)
            if "verification_performed" in system_prompt:
                payload = json.loads(answer.content)
                if "Исправь ответ" not in prompt:
                    payload[field] = [warning]
                    del payload[other]
                elif change != "drop":
                    payload[field if change == "keep" else other] = [warning]
                answer.content = json.dumps(payload)
            return answer

    path = tmp_path / "report.txt"
    path.write_text("Документ", encoding="utf-8")
    result = run_document(str(path), IncompleteLLM(), settings)
    assert result.final == "Итоговый mock-результат анализа."
    assert result.token_usage.by_agent["Final Verification"].total_tokens == 60
    assert result.final_review.status == ("needs_review" if change == "keep" else "not_evaluated")
    if change == "keep":
        assert getattr(result.final_review, field) == [warning]


def test_legacy_result_without_review_is_accepted():
    legacy = {
        "analysis": "Анализ",
        "summary": "Сводка",
        "fact_check": {
            "verification_summary": "Проверено",
            "doubtful_claims": [],
            "contradictions": [],
            "neuroslop": {
                "probability": 0.15,
                "explanation": "Эвристическая оценка",
            },
        },
        "final": "Итог",
    }

    result = AnalysisResults.model_validate(legacy)

    assert result.final_review is None


@pytest.mark.parametrize("timeout, expected_tokens", [(None, 150), ("short", 150), ("long", 270)])
def test_final_review_survives_storage_and_api(monkeypatch, settings, timeout, expected_tokens):
    attempts = []
    if timeout == "long":
        settings = replace(settings, chunk_target_tokens=8, chunk_overlap_tokens=1)
    if timeout:
        ask = MockLLMClient.ask

        def flaky(self, prompt, *, system_prompt=""):
            if "Итоговый mock-результат" in prompt:
                attempts.append(1)
                if len(attempts) > 1:
                    raise TimeoutError()
                return ask(self, prompt).model_copy(update={"content": ""})
            return ask(self, prompt, system_prompt=system_prompt)

        monkeypatch.setattr(MockLLMClient, "ask", flaky)
        monkeypatch.setattr("multi_agent_docs.llm.client.sleep", lambda delay: None)
    service = create_analysis_service(settings)
    monkeypatch.setattr(
        "multi_agent_docs.main.create_analysis_service",
        lambda: service,
    )

    with TestClient(app) as client:
        accepted = client.post(
            "/analyze",
            files={
                "file": (
                    "document.txt",
                    "Строительство дома занимает 30 дней.".encode("utf-8"),
                    "text/plain",
                )
            },
        )
        assert accepted.status_code == 202
        document_id = accepted.json()["id"]

        deadline = time.monotonic() + 3
        while True:
            response = client.get(f"/documents/{document_id}")
            assert response.status_code == 200
            detail = response.json()
            if detail["status"] in {"completed", "failed"}:
                break
            if time.monotonic() >= deadline:
                raise AssertionError("Mock-анализ не завершился вовремя")
            time.sleep(0.01)

        assert detail["status"] == "completed", detail
        review = detail["results"]["final_review"]
        if timeout:
            assert len(attempts) == 3 and review["status"] == "not_evaluated"
            assert "недоступна" in review["verification_summary"]
            assert detail["results"]["final"].startswith("Итоговый mock")
            assert detail["results"]["fact_check"]["neuroslop"]["probability"] == pytest.approx(0.15)
            usage = detail["token_usage"]
            assert usage["by_agent"]["Final Verification"]["total_tokens"] == 30
            assert usage["total_tokens"] == expected_tokens
            assert sum(row["total_tokens"] for row in usage["by_agent"].values()) == expected_tokens
        else:
            assert review["verification_summary"] == "Mock-проверка завершена"
        assert review["doubtful_claims"] == []
        assert review["contradictions"] == []

    repository = DocumentRepository(Database(settings.database_path))
    stored = repository.get_by_id(document_id)
    assert stored.result["final_review"] == review

@pytest.mark.parametrize(
    "field",
    ["doubtful_claims", "contradictions"],
)
def test_report_with_flags_needs_review(tmp_path: Path, settings, field):
    class FlaggedLLM(MockLLMClient):
        def ask(self, prompt, *, system_prompt=""):
            answer = super().ask(prompt, system_prompt=system_prompt)

            if "Верни только JSON" in prompt:
                payload = json.loads(answer.content)
                payload[field] = ["Тестовое замечание"]
                answer.content = json.dumps(payload, ensure_ascii=False)

            return answer

    path = tmp_path / "document.txt"
    path.write_text("Строительство занимает 30 дней.", encoding="utf-8")

    result = run_document(str(path), FlaggedLLM(), settings)

    assert result.final_review is not None
    assert result.final_review.status == "needs_review"
    assert getattr(result.final_review, field) == ["Тестовое замечание"]


@pytest.mark.parametrize(
    "initial_has_flags, expected_status",
    [(False, "needs_review"), (True, "no_flags")],
)
def test_final_review_is_independent_of_initial_check(
    tmp_path: Path, settings, initial_has_flags, expected_status
):
    class DifferentChecksLLM(MockLLMClient):
        def __init__(self):
            self.check_calls = 0

        def ask(self, prompt, *, system_prompt=""):
            answer = super().ask(prompt, system_prompt=system_prompt)
            if "Верни только JSON" in prompt:
                self.check_calls += 1
                assert self.check_calls <= 2
                initial = self.check_calls == 1
                has_flags = initial_has_flags if initial else not initial_has_flags
                label = "Первичная" if initial else "Итоговая"
                payload = json.loads(answer.content)
                payload["verification_summary"] = f"{label} проверка"
                payload["doubtful_claims"] = [f"{label}: сомнение"] if has_flags else []
                payload["contradictions"] = [f"{label}: противоречие"] if has_flags else []
                answer.content = json.dumps(payload, ensure_ascii=False)
            return answer

    path = tmp_path / "document.txt"
    path.write_text("Строительство дома занимает 30 дней.", encoding="utf-8")
    llm = DifferentChecksLLM()

    result = run_document(str(path), llm, settings)

    assert llm.check_calls == 2
    assert result.final_review is not None
    assert result.final_review.status == expected_status
    assert result.fact_check.verification_summary == "Первичная проверка"
    assert result.final_review.verification_summary == "Итоговая проверка"
    assert result.fact_check.doubtful_claims == (
        ["Первичная: сомнение"] if initial_has_flags else []
    )
    assert result.fact_check.contradictions == (
        ["Первичная: противоречие"] if initial_has_flags else []
    )
    assert result.final_review.doubtful_claims == (
        [] if initial_has_flags else ["Итоговая: сомнение"]
    )
    assert result.final_review.contradictions == (
        [] if initial_has_flags else ["Итоговая: противоречие"]
    )


@pytest.mark.parametrize("case, calls", [
    ("fixed", 7), ("flagged", 7), ("unchanged", 6), ("warning_lost", 6),
    ("disabled", 5), ("unavailable", 7), ("empty", 8), ("bad_json", 8),
])
def test_bounded_report_repair(tmp_path, settings, monkeypatch, case, calls):
    source = "Парк электробусов увеличился с 80 до 150 единиц."
    wrong = "Парк электробусов увеличился со 150 до 220 единиц."
    warning = "Сроки не указаны."
    appendix = (
        "\n\n## Обязательные замечания Fact Checker\n\n"
        "### Неподтверждённые и сомнительные утверждения\n"
        f"- НЕ ПОДТВЕРЖДЕНО: {warning}"
    )
    original = wrong + appendix
    fixed = source + appendix

    class ReportLLM(MockLLMClient):
        checks = 0
        requests = 0

        def ask(self, prompt, *, system_prompt=""):
            self.requests += 1
            answer = super().ask(prompt, system_prompt=system_prompt)
            if "Верни только JSON" in prompt:
                self.checks += 1
                payload = json.loads(answer.content)
                if self.checks == 1:
                    payload["doubtful_claims"] = [warning]
                elif self.checks == 2:
                    assert original in prompt
                    payload["doubtful_claims"] = ["Число 220 отсутствует в документе"]
                else:
                    assert fixed in prompt
                    if case == "unavailable":
                        raise LLMError()
                    if case == "flagged":
                        payload["contradictions"] = ["Осталась ошибка"]
                    if case == "bad_json":
                        answer.content = "invalid"
                        return answer
                answer.content = json.dumps(payload)
            elif "Исправь ответ" in prompt:
                answer.content = "invalid"
            elif "Сформируй итоговый результат" in prompt:
                answer.content = wrong
            elif "Исправь только" in system_prompt:
                assert source in prompt and original in prompt and "Число 220" in prompt
                answer.content = {"unchanged": original, "warning_lost": source,
                                  "empty": " "}.get(case, fixed)
            return answer

    monkeypatch.setattr("multi_agent_docs.llm.client.sleep", lambda delay: None)
    path = tmp_path / "report.txt"
    path.write_text(source, encoding="utf-8")
    llm = ReportLLM()
    result = run_document(str(path), llm, replace(settings, final_repair_enabled=case != "disabled"))
    assert llm.requests == calls
    assert result.fact_check.doubtful_claims == [warning]
    assert result.final == (fixed if case == "fixed" else original)
    assert result.final_review.status == ("no_flags" if case == "fixed" else "needs_review")
    if case != "fixed":
        assert result.final_review.doubtful_claims == ["Число 220 отсутствует в документе"]
    assert result.token_usage.total_tokens == 30 * (calls - (case == "unavailable"))
    assert result.token_usage.by_agent["Fact Checker"].total_tokens == 30
    assert result.token_usage.by_agent["Analyzer"].total_tokens == 30
    if case == "fixed":
        assert result.token_usage.by_agent["Final Repair"].total_tokens == 30
        assert result.token_usage.by_agent["Final Verification"].total_tokens == 60


@pytest.mark.parametrize("ambiguous", [False, True])
def test_source_contradiction_is_not_rewritten(tmp_path, settings, ambiguous):
    source = "Дата запуска 12 мая. Дата запуска 14 мая."
    report = "В документе противоречие между датами 12 мая и 14 мая."

    class DatesLLM(MockLLMClient):
        def ask(self, prompt, *, system_prompt=""):
            answer = super().ask(prompt, system_prompt=system_prompt)
            if "Сформируй итоговый результат" in prompt:
                answer.content = report
            if "Верни только JSON" in prompt:
                payload = json.loads(answer.content)
                if report not in prompt or ambiguous:
                    payload["contradictions"] = ["12 мая и 14 мая"]
                answer.content = json.dumps(payload)
            return answer

    path = tmp_path / "dates.txt"
    path.write_text(source, encoding="utf-8")
    result = run_document(str(path), DatesLLM(), settings)
    assert result.final == report + (
        "\n\n## Обязательные замечания Fact Checker\n\n"
        "### Обнаруженные противоречия\n- 12 мая и 14 мая"
    )
    assert result.fact_check.contradictions == ["12 мая и 14 мая"]
    assert result.final_review.status == ("needs_review" if ambiguous else "no_flags")
    assert result.token_usage.total_tokens == 150
