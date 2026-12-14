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
            if prompt.startswith("Объедини анализы"):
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
    assert result.token_usage.by_agent["Fact Checker"].total_tokens == 90
    assert result.token_usage.total_tokens == 12 * 30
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
