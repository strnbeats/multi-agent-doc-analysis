from dataclasses import replace
from threading import Event

import pytest

from multi_agent_docs import runner
from multi_agent_docs.errors import PipelineError
from multi_agent_docs.ingestion.chunking import split_document
from multi_agent_docs.llm.mock_client import MockLLMClient
from multi_agent_docs.orchestration import prepare_document, reduce_results


def test_parallel_results_keep_source_order_and_usage(tmp_path, settings, monkeypatch):
    path = tmp_path / "source.txt"
    path.write_text("Первый раздел.\n\nВторой раздел.\n\nТретий раздел.")
    original = runner.chunk_app.invoke
    second_done = Event()
    completed = []
    clients = []

    def delayed(state):
        clients.append(state["llm"])
        if state["text"].startswith("Первый"):
            assert second_done.wait(5)
        result = original(state)
        result["analysis"] = state["text"]
        completed.append(state["text"])
        if state["text"].startswith("Второй"):
            second_done.set()
        return result

    class Recording(MockLLMClient):
        def ask(self, prompt, *, system_prompt=""):
            if system_prompt.startswith("Объедини анализы"):
                assert len(completed) == 3
                assert prompt.index("Первый") < prompt.index("Второй") < prompt.index("Третий")
                self.reduced = True
            return super().ask(prompt, system_prompt=system_prompt)

    monkeypatch.setattr(runner.chunk_app, "invoke", delayed)
    client = Recording()
    options = replace(settings, chunk_workers=2, chunk_target_tokens=6, chunk_overlap_tokens=0)
    result = runner.run_document(str(path), client, options)
    assert client.reduced
    assert completed == ["Второй раздел.", "Первый раздел.", "Третий раздел."]
    assert clients[0] is not clients[1]
    assert result.token_usage.by_agent["Analyzer"].total_tokens == 90
    assert result.token_usage.by_agent["Fact Checker"].total_tokens == 120
    assert result.token_usage.total_tokens == 11 * 30
    assert result.final_review.status == "no_flags"


def test_failed_batch_never_reaches_synthesis(tmp_path, settings, monkeypatch):
    path = tmp_path / "source.txt"
    path.write_text("Первый раздел.\n\nВторой раздел.\n\nТретий раздел.")
    original = runner.chunk_app.invoke
    seen = []

    def fail_one(state):
        seen.append(state["text"])
        if state["text"].startswith("Второй"):
            raise PipelineError("Ошибка части")
        return original(state)

    monkeypatch.setattr(runner.chunk_app, "invoke", fail_one)
    monkeypatch.setattr(runner.synthesis_app, "invoke", lambda state: pytest.fail("partial report"))
    options = replace(settings, chunk_workers=2, chunk_target_tokens=6, chunk_overlap_tokens=0)
    with pytest.raises(PipelineError, match="Ошибка части"):
        runner.run_document(str(path), MockLLMClient(), options)
    assert sorted(seen) == sorted(["Первый раздел.", "Второй раздел."])


def test_duplicate_or_reordered_parts_rejected():
    part = dict(chunk_id="a", token_count=1, text="a")
    other = dict(part, chunk_id="b", text="b")
    with pytest.raises(PipelineError):
        prepare_document(dict(text="a b", chunks=[part, part]))
    with pytest.raises(PipelineError):
        reduce_results(dict(chunks=[part, other], chunk_results=[other, part]))


def test_complete_records_survive_splitting():
    lines = [f"Карточка {i}. Архивариус проверил наличие подписей и передал копию ведомости на хранение."
             for i in range(1, 76)]
    chunks = split_document("\n".join(lines), MockLLMClient(), 850, 40)
    assert len(chunks) > 1
    actual = [line for text, _ in chunks for line in text.splitlines()]
    assert list(dict.fromkeys(actual)) == lines
    assert all(n <= 850 for _, n in chunks)


@pytest.mark.parametrize("workers", [0, 5])
def test_worker_limits(settings, workers):
    with pytest.raises(ValueError, match="CHUNK_WORKERS"):
        replace(settings, chunk_workers=workers)


def test_token_overflow_keeps_the_first_row_whole():
    source = "a b c d e f g h i j\nx y"
    chunks = split_document(source, MockLLMClient(), 10, 0)
    assert chunks == [("a b c d e f g h i j", 10), ("x y", 2)]


def test_summary_only_error_reaches_report(tmp_path, settings):
    import json

    class Incorrect(MockLLMClient):
        def ask(self, prompt, *, system_prompt=""):
            answer = super().ask(prompt, system_prompt=system_prompt)
            if prompt.startswith("Сожми"):
                answer.content = "Получено 99 заявок."
            if '"summary": "Получено 99 заявок."' in prompt and '"source_text":' in prompt:
                assert "12 заявок" in prompt
                payload = json.loads(answer.content)
                payload["contradictions"] = ["99 вместо 12"]
                answer.content = json.dumps(payload)
            return answer

    path = tmp_path / "source.txt"
    path.write_text("Получено 12 заявок.\n\nРешение ожидается завтра.")
    options = replace(settings, chunk_target_tokens=8, chunk_overlap_tokens=0)
    result = runner.run_document(str(path), Incorrect(), options)
    assert "Сводка: 99 вместо 12" in result.fact_check.contradictions
    assert "Сводка: 99 вместо 12" in result.final


def test_reducer_bounds_every_prompt():
    from multi_agent_docs.orchestration import _reduce_texts
    from multi_agent_docs.models import TokenUsage
    from multi_agent_docs.errors import DocumentTooLargeError

    class Meter(MockLLMClient):
        calls = 0

        def ask(self, prompt, *, system_prompt=""):
            assert self.count_tokens(system_prompt + "\n" + prompt) <= 40
            self.calls += 1
            return super().ask(prompt, system_prompt=system_prompt)

    llm = Meter()
    _reduce_texts(["слово " * 9] * 6, "Сведи", llm, TokenUsage(), "Reducer", 40)
    assert llm.calls > 1
    with pytest.raises(DocumentTooLargeError):
        _reduce_texts(["а", "б"], "Сведи", llm, TokenUsage(), "Reducer", 2)


def test_quote_location():
    from multi_agent_docs.agents.analyzer.tools import locate_quotes
    assert locate_quotes("«мир» «дом»", "Привет мир") == "«мир» [симв. 8–10] «дом» [нет точного совпадения]"
