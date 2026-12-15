"""Ошибки формата и смысловые расхождения, наблюдавшиеся при работе с GigaChat."""

import json
from unittest.mock import Mock

import pytest

from multi_agent_docs.agents.final_verification import check_report
from multi_agent_docs.agents.report_repair import (
    _apply_proposal,
    _safe_edit,
    repair_report,
)
from multi_agent_docs.models import LLMAnswer, TokenCount, TokenUsage


def check(quote, verdict="supported", number=1, key="document", reason="Сведения подтверждены"):
    return {
        "claim": number,
        "verdict": verdict,
        "reason": reason,
        "evidence": [{"quote": quote, "chunk_id": key}],
    }


def assessment(*checks, **other):
    payload = {
        "verification_performed": True,
        "verification_summary": "Сверено",
        "checks": list(checks),
        "contradictions": [],
        "doubtful_claims": [],
    }
    return json.dumps({**payload, **other}, ensure_ascii=False)


def edit(old, new, **changes):
    return {
        "claim_id": 1,
        "original": old,
        "replacement": new,
        "reason": "Уточнено по документу",
        "evidence_ids": ["document"],
        **changes,
    }


def run_review(source, report, *responses):
    client = Mock()
    client.count_tokens.side_effect = lambda t: len(t.split())
    client.ask.side_effect = [LLMAnswer(content=r, usage=TokenCount(total_tokens=5)) for r in responses]
    state = {
        "llm": client,
        "token_usage": TokenUsage(),
        "final": report,
        "fact_check": {"doubtful_claims": [], "contradictions": []},
    }
    sources = [{"chunk_id": "document", "text": source}]
    state["final_review"] = check_report(state, sources, report)
    config = {
        "configurable": {
            "review_budget": 6000,
            "source_tokens": len(source.split()),
            "final_repair_enabled": True,
        }
    }
    repair_report(state, sources, config)
    return state


@pytest.mark.parametrize(
    "old,source",
    [
        ("Именно скидка устранила очереди.", "После скидки очереди сократились."),
        ("Обновление вызвало рост заказов.", "Рост заказов совпал с обновлением."),
        ("Новая линия обеспечила рост продаж.", "Вслед за запуском новой линии продажи выросли."),
    ],
)
def test_time_order_is_not_causation_even_with_persuasive_explanation(old, source):
    response = assessment(check(source, reason=f"{old} Это эквивалентный пересказ слов {source}"))
    result = run_review(source, old, response)
    assert result["final_review"]["status"] == "needs_review"
    assert result["llm"].ask.call_count == 1


def test_causal_claim_supported_by_explicit_source():
    source = "После ремонта расход снизился. Именно ремонт вызвал снижение расхода."
    old = "Именно ремонт вызвал снижение расхода."
    assert run_review(source, old, assessment(check(old)))["final_review"]["status"] == "no_flags"


@pytest.mark.parametrize("key", [1, "source_5", "идентификатор"])
def test_claim_as_text_optional_period_and_ordinal_source(key):
    source = "Протокол составлен."
    result = run_review(
        source,
        source,
        assessment(
            check(source, number=source[:-1], key=key), verification_summary="результат и ограничения"
        ),
    )
    assert result["final_review"]["status"] == "no_flags"
    assert "результат и ограничения" not in result["final_review"]["verification_summary"]


def test_repeated_claim_does_not_authorize_ambiguous_binding():
    source = "Монтаж выполнен."
    result = run_review(
        source, source + "\n" + source, assessment(check(source, number=source), check(source, number=2))
    )
    assert result["final_review"]["doubtful_claims"][0].startswith("Частичная")


def test_nested_duplicate_not_counted_twice():
    quote = "Дата неизвестна."
    note = check(quote, "unsupported", reason="Нет точной даты")
    result = run_review(quote, "Выпуск в марте.", assessment(note, doubtful_claims=[note, note]))
    assert len(result["final_review"]["doubtful_claims"]) == 1


def test_percentage_reformulation_requires_successful_independent_review():
    source = "Охват вырос с 20% до 30%."
    old = "Доля охвата выросла на 10 процентов."
    new = "Доля охвата выросла с 20% до 30%."
    proposal = json.dumps({"edits": [edit(old, new)]})
    first = assessment(check(source, "contradicted", reason="Перепутаны проценты и пункты."))
    assert _safe_edit(old, new, {1: [source]}, source)
    result = run_review(
        source, old, first, proposal, assessment(check(source, reason="Охват вырос с 20% до 30%."))
    )
    assert result["final"] == new and result["final_review"]["status"] == "no_flags"
    assert result["token_usage"].by_agent["Final Verification"].total_tokens == 10
    assert result["token_usage"].by_agent["Final Repair"].total_tokens == 5
    assert old not in result["llm"].ask.call_args.args[0]
    failed = run_review(
        source, old, first, proposal, assessment(check(source, "unsupported", reason="Нет оснований"))
    )
    assert failed["final"] == old and failed["final_review"]["status"] == "needs_review"


def test_repair_never_picks_one_of_two_supported_numbers():
    old = "Производство за год составило ровно 300 тонн."
    quote = "По реестру объём производства за год составил 200 тонн."
    source = "По отчёту производство за год составило 300 тонн.\n\n" + quote
    result = run_review(source, old, assessment(check(quote, "contradicted", reason="В реестре меньше.")))
    assert result["llm"].ask.call_count == 1 and result["final"] == old


def test_local_application_keeps_identical_sibling_and_primary_appendix():
    old, new = "Вход разрешён.", "Вход не разрешён."
    text = old + "\n\n" + old
    proposal = json.dumps({"edits": [edit(old, new, claim_id=2)]})
    suffix = "\n\n## Обязательные замечания Fact Checker\n\n- Есть исключения"
    actual = _apply_proposal(proposal, text, suffix, {2: [new]}, [{"chunk_id": "document", "text": new}])
    assert actual == old + "\n\n" + new + suffix


@pytest.mark.parametrize(
    "changes",
    [
        {"claim_id": 2},
        {"claim_id": True},
        {"original": "Чужой текст."},
        {"evidence_ids": ["missing"]},
        {"replacement": "Исправлено.\nЛишний текст."},
        {"replacement": "Исправлено. Другой абзац."},
        {"reason": " "},
        {"replacement": ""},
        {"evidence_ids": []},
        {"extra": 42},
    ],
)
def test_malformed_edits_cannot_touch_original(changes):
    old, new = "Сбор оплачен.", "Сбор не оплачен."
    raw = json.dumps({"edits": [edit(old, new, **changes)]})
    with pytest.raises(ValueError):
        _apply_proposal(raw, old, "", {1: [new]}, [{"chunk_id": "document", "text": new}])


def test_duplicate_edits_and_mismatched_citations():
    old, new = "Отдел работает.", "Отдел закрыт."
    source = [{"chunk_id": "document", "text": new}]
    for edits, proof in (([edit(old, new)] * 2, new), ([edit(old, new)], "Другое утверждение.")):
        with pytest.raises(ValueError):
            _apply_proposal(json.dumps({"edits": edits}), old, "", {1: [proof]}, source)


def test_conflicting_category_does_not_authorize_replacement():
    old = "Посылка точно принадлежит классу В."
    quote = "В архиве посылка принадлежит классу А."
    source = quote + "\nВ акте посылка принадлежит классу В."
    result = run_review(source, old, assessment(check(quote, "contradicted")))
    assert result["llm"].ask.call_count == 1 and result["final_review"]["status"] == "needs_review"


def test_repeated_report_cannot_be_the_only_evidence():
    old = "График изменён."
    result = run_review("График на утверждении.", old, assessment(check(old, "contradicted", key="report")))
    assert result["final_review"]["doubtful_claims"][0].startswith("Частичная")


def test_unexplained_distant_value_cannot_be_ignored():
    first = "Годовой расход топлива составил 83 тонны."
    other = "Согласно сверке годовой расход топлива составил 97 тонн."
    source = first + "\n\n" + "Приложение с пояснениями. " * 45 + "\n\n" + other
    result = run_review(source, first, assessment(check(first)))
    assert result["final_review"]["status"] == "needs_review"
    assert any(first in item and other in item for item in result["final_review"]["doubtful_claims"])
    assert result["llm"].ask.call_count == 1


def test_comparison_in_report_is_not_a_source_reference():
    old, source = "Шлюз открыт.", "Шлюз закрыт."
    item = check(source, "contradicted")
    item["evidence"].append({"chunk_id": "report", "quote": old})
    result = run_review(source, old, assessment(item), '{"edits":[]}')
    assert result["final"] == old
    assert result["final_review"]["contradictions"]
    assert not result["final_review"]["doubtful_claims"]


def test_two_structured_edits_in_reverse_order_leave_middle_untouched():
    a, b = "Масса 110 кг.", "Длина 15 м."
    x, y = "Масса 100 кг.", "Длина 12 м."
    original = f"{a}\n\nТовар принят.\n{b}"
    expected = f"{x}\n\nТовар принят.\n{y}"
    proposal = json.dumps({"edits": [edit(b, y, claim_id=3), edit(a, x)]})
    assert (
        _apply_proposal(
            proposal, original, "", {1: [x], 3: [y]}, [{"chunk_id": "document", "text": expected}]
        )
        == expected
    )


def test_changed_quantity_cannot_be_borrowed_from_unrelated_sentence():
    old = "Нагрузка выросла на 8 процентов."
    quote = "Нагрузка выросла с 10% до 18%."
    source = quote + " Покрытие составило 25%."
    assert not _safe_edit(old, "Нагрузка выросла с 10% до 25%.", {1: [quote]}, source)
