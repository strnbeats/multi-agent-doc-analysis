"""Проверка смены версий отчёта через runner и обе ветки LangGraph."""
import json
from dataclasses import replace

import pytest

from multi_agent_docs.agents.report_repair import MAX_REPAIRS
from multi_agent_docs.errors import LLMError
from multi_agent_docs.llm.mock_client import MockLLMClient
from multi_agent_docs.runner import run_document


class ReportLLM(MockLLMClient):
    """Сравнивает предложения с размеченным источником, выдаёт предложенные правки."""

    def __init__(self, source, report, *corrections):
        self.source = source
        self.report = report
        self.corrections = iter(corrections)
        self.reviews = []
        self.repairs = []
        self.check_error = None

    def ask(self, prompt, *, system_prompt=""):
        answer = super().ask(prompt, system_prompt=system_prompt)
        if "Сформируй итоговый результат" in prompt:
            answer.content = self.report
        elif "Исправь только" in system_prompt:
            self.repairs.append(prompt)
            assert self.source in prompt and self.reviews[-1] in prompt
            proposed = next(self.corrections, None)
            assert proposed is not None, "Лишняя попытка правки"
            if isinstance(proposed, Exception):
                raise proposed
            answer.content = proposed
        elif "verification_performed" in system_prompt:
            if self.check_error:
                raise self.check_error
            assert self.source in prompt
            current = prompt.split("ИТОГОВЫЙ ОТЧЁТ:\n")[1].split("\n\nНачала предложений")[0]
            self.reviews.append(current)
            payload = json.loads(answer.content)
            expected = self.source.splitlines()
            for item, actual, correct in zip(payload["checks"], current.splitlines(), expected):
                item["evidence"][0]["quote"] = correct
                if correct != actual:
                    item.update(verdict="contradicted", reason="В документе другое значение.")
            answer.content = json.dumps(payload)
        return answer


def run(tmp_path, settings, llm):
    path = tmp_path / "source.txt"
    path.write_text(llm.source, encoding="utf-8")
    return run_document(str(path), llm, settings)


@pytest.mark.parametrize("target", [8000, 9])
def test_non_numeric_correction_uses_source_for_both_graph_paths(tmp_path, settings, target):
    good = "Договор подписал Орлов.\nКомиссия согласовала проект."
    bad = good.replace("Орлов", "Петров")
    llm = ReportLLM(good, bad, good)
    result = run(tmp_path, replace(settings, chunk_target_tokens=target, chunk_overlap_tokens=0), llm)
    assert result.final == good and result.final_review.status == "no_flags"
    assert llm.reviews == [bad, good]
    assert "Петров" in llm.repairs[0] and "другое значение" in llm.repairs[0]
    assert result.token_usage.by_agent["Final Verification"].total_tokens == 60
    assert ("Analysis Reducer" in result.token_usage.by_agent) == (target == 9)


def test_next_state_can_fix_one_remaining_issue_at_a_time(tmp_path, settings):
    good = "Срок 10 дней.\nЦена 20 рублей."
    bad = "Срок 90 дней.\nЦена 80 рублей."
    better = bad.replace("90", "10")
    llm = ReportLLM(good, bad, better, good)
    result = run(tmp_path, settings, llm)
    assert result.final == good and result.final_review.status == "no_flags"
    assert llm.reviews == [bad, better, good]
    assert "90 дней" not in llm.repairs[1]
    assert result.token_usage.by_agent["Final Repair"].total_tokens == 60
    assert result.token_usage.by_agent["Final Verification"].total_tokens == 90
    assert result.token_usage.by_agent["Fact Checker"].total_tokens == 30
    assert result.token_usage.total_tokens == 270


def test_fewer_issues_but_a_new_error_rolls_back(tmp_path, settings):
    good = "Срок 10 дней.\nЦена 20 рублей."
    bad = "Срок 90 дней.\nЦена 80 рублей."
    # 10 встречается в исходнике, но не является ценой.
    worse = "Срок 10 дней.\nЦена 10 рублей."
    llm = ReportLLM(good, bad, worse)
    result = run(tmp_path, settings, llm)
    assert llm.reviews == [bad, worse]
    assert result.final == bad and result.final_review.status == "needs_review"
    assert len(result.final_review.contradictions) == 2
    assert "80 рублей" in result.final_review.contradictions[1]


@pytest.mark.parametrize("candidate", [
    "Срок 10 дней.\nРаботы не начаты.",
    "Срок 10 дней.",
    "Срок 10 дней.\nРаботы начаты.\nВыдан аванс.",
    "Срок 12 дней.\nРаботы начаты.",
])
def test_unsafe_changes_rejected_before_another_request(tmp_path, settings, candidate):
    good = "Срок 10 дней.\nРаботы начаты."
    bad = good.replace("10", "90")
    llm = ReportLLM(good, bad, candidate)
    result = run(tmp_path, settings, llm)
    assert llm.reviews == [bad]
    assert result.final == bad and result.final_review.status == "needs_review"


def test_repeated_earlier_state_keeps_last_improvement(tmp_path, settings):
    good = "Срок 10 дней.\nЦена 20 рублей."
    bad = "Срок 90 дней.\nЦена 80 рублей."
    better = bad.replace("90", "10")
    llm = ReportLLM(good, bad, better, bad)
    result = run(tmp_path, settings, llm)
    assert llm.reviews == [bad, better] and len(llm.repairs) == 2
    assert result.final == better and result.final_review.status == "needs_review"
    flag, = result.final_review.contradictions
    assert "80 рублей" in flag


def test_iteration_cap_keeps_verified_progress_and_residual_flag(tmp_path, settings):
    def version(fixed):
        return "\n".join(f"Поставка {i if i <= fixed else i + 100} тонн." for i in range(1, 5))

    llm = ReportLLM(version(4), version(0), version(1), version(2), version(3), version(4))
    result = run(tmp_path, settings, llm)
    assert MAX_REPAIRS == 3 and len(llm.repairs) == MAX_REPAIRS
    assert llm.reviews == [version(i) for i in range(4)]
    assert result.final == version(3) and result.final_review.status == "needs_review"
    flag, = result.final_review.contradictions
    assert "104 тонн" in flag
    assert result.token_usage.total_tokens == 330


def test_error_after_an_improvement_keeps_current_state(tmp_path, settings):
    good = "Срок 10 дней.\nЦена 20 рублей."
    bad = "Срок 90 дней.\nЦена 80 рублей."
    better = bad.replace("90", "10")
    llm = ReportLLM(good, bad, better, LLMError())
    result = run(tmp_path, settings, llm)
    assert result.final == better and result.final_review.status == "needs_review"
    assert len(result.final_review.contradictions) == 1
    assert result.token_usage.by_agent["Final Repair"].total_tokens == 30


@pytest.mark.parametrize("target", [8000, 8])
def test_permanent_api_error_preserves_report_without_retry(tmp_path, settings, target):
    source = "Срок 10 дней.\nЦена 20 рублей."
    llm = ReportLLM(source, source)
    llm.check_error = LLMError()
    result = run(tmp_path, replace(settings, chunk_target_tokens=target, chunk_overlap_tokens=0), llm)
    assert result.final == source and result.final_review.status == "not_evaluated"
    assert "недоступна" in result.final_review.verification_summary
    assert result.token_usage.by_agent["Final Verification"].total_tokens == 0
    assert not llm.repairs


def test_repair_prompt_must_fit_even_if_report_fits(tmp_path, settings):
    llm = ReportLLM("Срок 10 дней.", "Срок 90 дней.")
    result = run(tmp_path, replace(settings, final_review_context_tokens=4096 + 7), llm)
    assert not llm.repairs and result.final == llm.report
    assert result.final_review.status == "needs_review"
    assert "контекст" in result.final_review.verification_summary


def test_unrelated_true_sentence_cannot_replace_a_disputed_fact(tmp_path, settings):
    llm = ReportLLM("Проект ведёт Орлов.\nПлан принят.", "Проект ведёт Петров.\nПлан принят.",
                    "План принят.\nПлан принят.")
    result = run(tmp_path, settings, llm)
    assert result.final == llm.report and result.final_review.status == "needs_review"
    assert llm.reviews == [llm.report]


def test_wrong_value_can_occur_elsewhere_in_the_source(tmp_path, settings):
    source = "Срок 10 дней.\nЦена 20 рублей."
    llm = ReportLLM(source, source.replace("10", "20"), source)
    result = run(tmp_path, settings, llm)
    assert result.final == source and result.final_review.status == "no_flags"
    assert len(llm.reviews) == 2


def test_partial_recheck_cannot_promote_a_candidate(tmp_path, settings):
    class IncompleteRecheck(ReportLLM):
        def ask(self, prompt, *, system_prompt=""):
            answer = super().ask(prompt, system_prompt=system_prompt)
            if len(self.reviews) == 2:
                payload = json.loads(answer.content)
                payload["checks"].pop()
                answer.content = json.dumps(payload)
            return answer

    good = "Срок 10 дней.\nЦена 20 рублей."
    llm = IncompleteRecheck(good, good.replace("10", "90"), good)
    result = run(tmp_path, settings, llm)
    assert result.final == llm.report and result.final_review.status == "needs_review"
    assert "90 дней" in result.final_review.contradictions[0]
    assert len(llm.reviews) == 2


def test_disagreement_between_distant_sections_reaches_graph_without_repair(tmp_path, settings):
    class ConflictingSource(MockLLMClient):
        def __init__(self):
            self.verifications = []

        def ask(self, prompt, *, system_prompt=""):
            assert "Исправь только" not in system_prompt
            answer = super().ask(prompt, system_prompt=system_prompt)
            if "Сформируй итоговый результат" in prompt:
                answer.content = "Бюджет: 80 рублей."
            if "verification_performed" in system_prompt:
                self.verifications.append(prompt)
            return answer

    paragraphs = ["Бюджет: 80 рублей."] + ["Новости культуры."] * 9 + ["Бюджет: 90 рублей."]
    llm = ConflictingSource()
    llm.source = "\n\n".join(paragraphs)
    result = run(tmp_path, replace(settings, chunk_target_tokens=7, chunk_overlap_tokens=0,
                                   final_review_context_tokens=4096 + 9), llm)
    prompt, = llm.verifications
    assert "Новости культуры" not in prompt
    assert "Бюджет: 80 рублей." in prompt and "Бюджет: 90 рублей." in prompt
    coverage, conflict = result.final_review.doubtful_claims
    assert "Частичная" in coverage and result.final_review.status == "needs_review"
    assert "[chunk_0001] 80" in conflict and "[chunk_0011] 90" in conflict


def test_reworded_reason_does_not_hide_verified_progress(tmp_path, settings):
    class Reworded(ReportLLM):
        def ask(self, prompt, *, system_prompt=""):
            answer = super().ask(prompt, system_prompt=system_prompt)
            if "verification_performed" in system_prompt and len(self.reviews) == 2:
                payload = json.loads(answer.content)
                payload["checks"][1]["reason"] = "Цена расходится с приведённой цитатой."
                answer.content = json.dumps(payload)
            return answer

    good = "Срок 10 дней.\nЦена 20 рублей."
    bad = "Срок 90 дней.\nЦена 80 рублей."
    llm = Reworded(good, bad, bad.replace("90", "10"), good)
    result = run(tmp_path, settings, llm)
    assert result.final == good and len(llm.reviews) == 3


@pytest.mark.parametrize("old,new,proof", [
    ("Тариф 30 рублей только для детей.", "Тариф 20 рублей.", "Тариф 20 рублей."),
    ("Цена 30 рублей.\n\nВход свободный.", "Цена 20 рублей.\nВход свободный.", "Цена 20 рублей."),
    ("- Цена 30 рублей.", "Цена 20 рублей.", "Цена 20 рублей."),
    ("Цена 30 рублей с доставкой по области.", "Цена 20 рублей.", "Цена 20 рублей."),
    ("Поезд останавливается в 10 часов.", "Поезд не останавливается в 11 часов.",
     "Поезд останавливается в 11 часов."),
    ("Поезд не останавливается в 10 часов.", "Поезд останавливается в 11 часов.",
     "Поезд не останавливается в 11 часов."),
    ("Город утвердил смету.", "Город провёл фестиваль.", "Город провёл фестиваль."),
])
def test_repair_keeps_conditions_layout_and_other_details(old, new, proof):
    from multi_agent_docs.agents.report_repair import _safe_edit
    assert not _safe_edit(old, new, {1: [proof]}, proof)


def test_same_claim_with_changed_evidence_is_a_new_issue():
    from multi_agent_docs.agents.report_repair import _issues
    def issues(quote):
        return _issues({"doubtful_claims": [], "contradictions": [f"№1 «Длина 3 км.» — исправить [doc] «{quote}»"]})
    assert issues("Длина 4 км.") != issues("Длина 5 км.")


@pytest.mark.parametrize("ambiguous", [False, True])
def test_literal_replacement_needs_unique_source_and_recheck(tmp_path, settings, ambiguous):
    class Trusting(ReportLLM):
        def ask(self, prompt, *, system_prompt=""):
            answer = super().ask(prompt, system_prompt=system_prompt)
            if "verification_performed" in system_prompt:
                payload = json.loads(answer.content)
                payload["checks"][0].update(verdict="supported")
                answer.content = json.dumps(payload)
            return answer

    good = "Команда выступила в Казани."
    bad = "Команда выступила в Твери."
    llm = Trusting(good + ("\nКоманда выступила в Перми." if ambiguous else ""), bad)
    result = run(tmp_path, settings, llm)
    assert not llm.repairs
    assert result.final == (bad if ambiguous else good)
    assert llm.reviews == ([bad] if ambiguous else [bad, good])
    assert result.final_review.status == ("needs_review" if ambiguous else "no_flags")
