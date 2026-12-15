import pytest

from multi_agent_docs.agents.final_evidence import select_sources
from multi_agent_docs.agents.final_facts import canonical, values


@pytest.mark.parametrize(
    "a,b",
    [
        ("1,5 млрд", "1 500 000 000"),
        ("1500 млн", "1,5 миллиарда"),
        ("сто двадцать три тысячи", "123000"),
        ("три триллиона", "3000 млрд"),
        ("минус пять", "−5"),
        ("-1 250,50", "-1250.5"),
        ("12 гектаров", "120000 м²"),
        ("1 м³", "1000 литров"),
        ("15 м/с", "54 км/ч"),
        ("1:05", "01:05"),
        ("I квартал 2023 года", "первый квартал 2023 год"),
        ("29 февраля 2024 года", "2024-02-29"),
        ("2,5 кг", "2500 граммов"),
        ("от -4 до -2 км", "-4000–-2000 м"),
        ("1 000", "1000"),
        ("1.5", "1,5"),
        ("1000 метров", "1 километр"),
        ("1,5 млн рублей", "1 500 000 руб."),
        ("2026-03-05", "5 марта 2026 года"),
        ("01.04.2025", "1 апреля 2025"),
        ("3 часа", "180 минут"),
        ("250 мл", "0,25 л"),
    ],
)
def test_equivalent_units_dates_and_scales(a, b):
    assert canonical(a) == canonical(b)


@pytest.mark.parametrize(
    "a,b",
    [
        ("2%", "2 процентных пункта"),
        ("1 кг", "1 г"),
        ("01.05.2024", "05.01.2024"),
        ("30 евро", "30 долларов"),
    ],
)
def test_incompatible_values_remain_distinct(a, b):
    assert values(a) != values(b)


def test_inflections_and_equivalent_length_survive_distraction():
    docs = [
        "Прокладку кабеля окончили на отметке 1 км.",
        "Остаток провода 30 м.",
        "Бригада заменила датчики на щите.",
    ]
    chunks = [{"chunk_id": str(i), "text": t, "token_count": len(t.split())} for i, t in enumerate(docs)]
    selected, _ = select_sources(chunks, "Длина проложенного кабеля составляет 1 000 метров.", 9)
    assert [c["chunk_id"] for c in selected] == ["0"]


def test_dynamic_selection_covers_more_than_eight_distinct_topics():
    facts = [
        "Электроснабжение",
        "Водоотведение",
        "Подъёмники",
        "Мощение",
        "Столовая",
        "Архив",
        "Лестницы",
        "Въезды",
        "Озеленение",
        "Гараж",
        "Освещение",
        "Контроль",
    ]
    chunks = [{"chunk_id": str(i), "text": f"{key} готово.", "token_count": 2} for i, key in enumerate(facts)]
    selected, _ = select_sources(chunks, "\n".join(facts), 24)
    assert len(selected) == 12


def test_separate_clauses():
    from multi_agent_docs.agents.final_evidence import sentences

    assert sentences("Иван сдал отчёт, а Мария оплатила заказ.") == [
        "Иван сдал отчёт",
        "а Мария оплатила заказ.",
    ]


@pytest.mark.parametrize(
    "broken,expected", [(set(), "no_flags"), ({2}, "needs_review"), ({1, 2, 3}, "not_evaluated")]
)
def test_bounded_batches_and_failure_accounting(broken, expected):
    from multi_agent_docs.agents.final_verification import check_report
    from multi_agent_docs.errors import LLMError
    from multi_agent_docs.llm.mock_client import MockLLMClient
    from multi_agent_docs.models import TokenUsage

    class BatchLLM(MockLLMClient):
        calls = 0

        def ask(self, prompt, *, system_prompt=""):
            self.calls += 1
            if self.calls in broken:
                raise LLMError()
            return super().ask(prompt, system_prompt=system_prompt)

    llm = BatchLLM()
    state = {
        "token_usage": TokenUsage(),
        "llm": llm,
        "fact_check": {"contradictions": [], "doubtful_claims": []},
    }
    report = "\n".join(f"Положение {i} вступило в силу." for i in range(56))
    result = check_report(state, [{"chunk_id": "doc", "text": report}], report)
    assert result["status"] == expected
    assert llm.calls == 3 and state["token_usage"].total_tokens == (3 - len(broken)) * 30
    if expected == "needs_review":
        assert "25–48" in result["doubtful_claims"][0]


def test_sample_batches_have_separate_evidence_and_global_indices():
    import json

    from multi_agent_docs.llm.mock_client import MockLLMClient
    from multi_agent_docs.models import TokenUsage
    from multi_agent_docs.orchestration import _review_long_document

    class Recording(MockLLMClient):
        def __init__(self):
            self.prompts = []

        def ask(self, prompt, *, system_prompt=""):
            self.prompts.append(prompt)
            answer = super().ask(prompt, system_prompt=system_prompt)
            data = json.loads(answer.content)
            data["checks"][0].update(verdict="unsupported", reason="Недостаточно данных")
            answer.content = json.dumps(data)
            return answer

    llm = Recording()
    result = {
        "final": "Платформа открыта.\n" * 24 + "Строительство завершено.",
        "llm": llm,
        "token_usage": TokenUsage(),
        "fact_check": {"doubtful_claims": [], "contradictions": []},
    }
    chunks = [
        {"chunk_id": str(i), "text": t, "token_count": 2}
        for i, t in enumerate(["Платформа закрыта.", "Архив документов.", "Строительство ведётся."])
    ]
    _review_long_document({"chunks": chunks}, result, {"configurable": {"review_budget": 50}})
    assert len(llm.prompts) == 2 and result["token_usage"].total_tokens == 60
    assert "Строительство" not in llm.prompts[0] and "Платформа" not in llm.prompts[1]
    review = result["final_review"]
    assert review["status"] == "needs_review"
    assert [flag.split()[0] for flag in review["doubtful_claims"][1:]] == ["№1", "№25"]


def _positive(report, source, *, quote=None, reason=""):
    from multi_agent_docs.agents.final_verification import _Response, review_draft

    evidence = [{"chunk_id": "doc", "quote": quote or source}]
    response = _Response(
        verification_performed=True,
        verification_summary="Сверено",
        doubtful_claims=[],
        contradictions=[],
        checks=[{"claim": 1, "verdict": "supported", "evidence": evidence, "reason": reason}],
    )
    return review_draft(response, [report], [{"chunk_id": "doc", "text": source}])


@pytest.mark.parametrize(
    "source,report",
    [
        ("До склада 1 000 м.", "До склада 1 километр."),
        ("Выплата 1,5 млн рублей.", "Выплата 1500000 рублей."),
        ("Доставка 10.02.2025.", "Доставка 10 февраля 2025 года."),
        ("Контракт на трое суток.", "Контракт на 72 часа."),
        ("Допуск 100–200 мм.", "Допуск 100 до 200 мм."),
    ],
)
def test_normalized_values_do_not_override_supported(source, report):
    assert not _positive(report, source)["doubtful_claims"]


@pytest.mark.parametrize(
    "source,report",
    [
        ("Расход выше нормы.", "Расход ниже нормы."),
        ("Тариф снижен на 2 процентных пункта.", "Тариф снижен на 2 процента."),
        ("Принято 74 заявки.", "Принято 47 заявок."),
        ("Пополнение ожидается к лету.", "Пополнение состоялось к лету."),
        ("После визита спрос вырос.", "Благодаря визиту спрос вырос."),
        ("Окно с мая по июль.", "Окно с марта по июль."),
        ("Доступ только при наличии билета.", "Доступ без билета."),
        ("Тираж 12–17 тысяч.", "Тираж 12–18 тысяч."),
        ("Выплата 500 евро.", "Выплата 500 долларов."),
        ("Выручка компании «Маяк» выросла.", "Выручка компании «Старт» выросла."),
    ],
)
def test_positive_label_does_not_hide_unjustified_change(source, report):
    assert _positive(report, source)["doubtful_claims"]


@pytest.mark.parametrize("quote", ["Парк", "Завезли 20 книг.", "20"])
def test_true_but_irrelevant_quote_is_incomplete(quote):
    review = _positive("Парк пополнился на 20 автобусов.", "Парк открыт. Завезли 20 книг.", quote=quote)
    assert review["doubtful_claims"][0].startswith("Частичная проверка")


def test_paraphrase_requires_link_for_disjoint_wording():
    source, report = "Порт недоступен.", "Гавань закрыта."
    reason = "Порт и гавань здесь обозначают один объект, недоступен означает закрыта."
    assert not _positive(report, source, reason=reason)["doubtful_claims"]


def test_competing_versions_have_both_citations_even_with_clean_label():
    from multi_agent_docs.agents.final_evidence import competing_values

    report = "Длина трассы 15 км."
    sources = [{"chunk_id": "first", "text": report}, {"chunk_id": "last", "text": "Длина трассы 9 км."}]
    (problem,) = competing_values(report, sources)
    assert "[first]" in problem and "[last]" in problem
    sources[-1]["text"] = "Длина трассы 15 000 метров."
    assert not list(competing_values(report, sources))


@pytest.mark.parametrize(
    "summary",
    [
        "Обнаружены противоречия",
        "Проверка выполнена частично",
        "Нет доступа к источнику",
        "Не удалось сверить сведения",
    ],
)
def test_direct_route_does_not_promote_partial_summary(summary):
    from multi_agent_docs.agents.final_verification import route_review

    state = {"final_review": {"verification_summary": summary, "doubtful_claims": [], "contradictions": []}}
    assert route_review(state) == "needs_review"


def test_numeric_query_retrieves_explicit_gap_as_context_only():
    chunks = [
        {"chunk_id": "missing", "text": "Таблица составлена без разбивки по городам.", "token_count": 6},
        {"chunk_id": "weather", "text": "Прогноз погоды на завтра.", "token_count": 4},
    ]
    selected, _ = select_sources(chunks, "Доля Липецка равна 20%.", 6)
    assert [c["chunk_id"] for c in selected] == ["missing"]
    assert select_sources(chunks, "Рынок закрыт.", 6) == ([], "")


def test_distant_countervalue_beats_new_word_in_unrelated_fragment():
    texts = ["Предел загрузки 100 МБ.", "Заказчиков приглашают на совещание.", "Лимит загрузки 50 МБ."]
    chunks = [{"chunk_id": str(i), "text": t, "token_count": 4} for i, t in enumerate(texts)]
    chosen, _ = select_sources(chunks, "Заказчик может загрузить 100 МБ.", 8)
    assert [c["chunk_id"] for c in chosen] == ["0", "2"]


def test_negation_crosses_batch_boundary():
    from multi_agent_docs.agents.final_evidence import opposite_claims

    report = "Заказ отправлен.\n" + "Статус известен.\n" * 25 + "Заказ не отправлен."
    (flag,) = opposite_claims(report)
    assert "№1 " in flag and "№27 " in flag


def test_named_measurements_of_two_objects_are_distinct():
    from multi_agent_docs.agents.final_evidence import competing_values

    lines = ["Длина трассы А 30 км.", "Длина трассы Б 40 км."]
    assert not list(competing_values(lines[0], [{"chunk_id": "routes", "text": "\n".join(lines)}]))


def test_spoken_values_ranges_and_similar_word_prefixes():
    assert not _positive("Собрано три комплекта.", "Собрано 3 комплекта.")["doubtful_claims"]
    assert values("Подготовлены три части.") == ["3"]
    assert values("2 промилле") == values("0,2%")
    assert values("1–3 км") == values("от 1000 до 3000 м")
    assert _positive("В списке 21 фамилия.", "В списке 22 фамилии.")["doubtful_claims"]


def test_unrelated_numbers_do_not_prove_a_total():
    from multi_agent_docs.agents.final_evidence import support_problem

    assert support_problem("Всего 10 коробок.", ["2 офиса", "5 автобусов"], "")
    assert support_problem("Всего 12 коробок.", ["2 партии", "5 коробок"], "")
    assert not support_problem("Всего 10 коробок.", ["2 партии", "5 коробок"], "")
