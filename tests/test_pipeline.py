from pathlib import Path
from dataclasses import replace

import pytest

import multi_agent_docs.runner as runner_module
from multi_agent_docs.errors import PipelineError
from multi_agent_docs.models import DocumentMetadata
from multi_agent_docs.runner import run_document

from conftest import FakeLLM


def test_pipeline_returns_structured_result(tmp_path: Path, settings):
    path = tmp_path / "document.txt"
    path.write_text("Короткий содержательный документ.", encoding="utf-8")
    result = run_document(str(path), FakeLLM(), settings)
    assert result.fact_check.neuroslop.probability == 0.25
    assert result.token_usage.total_tokens == 75
    assert set(result.token_usage.by_agent) == {
        "Analyzer",
        "Summary",
        "Fact Checker",
        "Final",
        "Final Verification",
    }


def test_fact_checker_retries_once_and_fails(tmp_path: Path, settings):
    path = tmp_path / "document.txt"
    path.write_text("Текст для проверки.", encoding="utf-8")
    with pytest.raises(PipelineError):
        run_document(str(path), FakeLLM(invalid_fact_checks=2), settings)


def test_fact_checker_repairs_json_once(tmp_path: Path, settings):
    path = tmp_path / "document.txt"
    path.write_text("Текст для проверки.", encoding="utf-8")
    result = run_document(str(path), FakeLLM(invalid_fact_checks=1), settings)
    assert result.fact_check.verification_summary == "Проверено"
    assert result.token_usage.by_agent["Fact Checker"].total_tokens == 30


def test_pipeline_reduces_multiple_chunks(tmp_path: Path, settings, monkeypatch, caplog):
    caplog.set_level("INFO", logger="multi_agent_docs")

    class FlakyLLM(FakeLLM):
        checks = 0

        def ask(self, prompt, *, system_prompt=""):
            if "Верни только JSON" in prompt:
                self.checks += 1
                if self.checks == 2:
                    raise TimeoutError()
            answer = super().ask(prompt, system_prompt=system_prompt)
            if self.checks == 3:
                answer.content = " "
            return answer

    monkeypatch.setattr("multi_agent_docs.llm.client.sleep", lambda delay: None)
    path = tmp_path / "large.txt"
    path.write_text("\n\n".join(["один два три четыре" for _ in range(8)]), encoding="utf-8")
    chunk_settings = replace(settings, chunk_target_tokens=8, chunk_overlap_tokens=1)
    llm = FlakyLLM()
    result = run_document(str(path), llm, chunk_settings)
    assert result.token_usage.by_agent["Analyzer"].total_tokens == 8 * 15
    assert result.token_usage.by_agent["Fact Checker"].total_tokens == 10 * 15
    assert "фрагмента 2/8" in caplog.text and "повторов 2" in caplog.text
    assert "один два три" not in caplog.text and result.final not in caplog.text
    assert result.analysis
    assert result.summary
    assert "Analysis Reducer" in result.token_usage.by_agent
    assert result.fact_check.neuroslop.probability == 0.25


def test_document_graph_without_runner_has_no_context_budget():
    chunks = [{"chunk_id": str(i), "text": word, "token_count": 1}
              for i, word in enumerate(["Раз", "Два"])]
    result = runner_module.document_app.invoke({
        "text": "Раз Два", "chunks": chunks, "llm": FakeLLM(),
        "metadata": DocumentMetadata(file_type="txt", size_bytes=13),
    })
    assert result["final_review"]["status"] == "not_evaluated"
    assert "Final Verification" not in result["token_usage"].by_agent


@pytest.mark.parametrize("target_tokens", [8_000, 8])
def test_pipeline_preserves_original_metadata(tmp_path: Path, settings, monkeypatch, target_tokens):
    payload = "\n\n".join(["один два три четыре" for _ in range(8)]).encode("utf-8")
    path = tmp_path / "source.TxT"
    path.write_bytes(payload)
    expected = {"file_type": "txt", "size_bytes": len(payload)}
    visited = []

    for name in ("app", "chunk_app", "synthesis_app"):
        graph = getattr(runner_module, name)

        def check_metadata(state, invoke=graph.invoke, graph_name=name):
            assert state["metadata"].model_dump() == expected
            visited.append(graph_name)
            output = invoke(state)
            assert output["metadata"].model_dump() == expected
            return output

        monkeypatch.setattr(graph, "invoke", check_metadata)

    active_settings = replace(settings, chunk_target_tokens=target_tokens, chunk_overlap_tokens=1)
    result = run_document(str(path), FakeLLM(), active_settings)
    assert result.metadata.model_dump() == expected
    if target_tokens == 8:
        assert visited.count("chunk_app") > 1
        assert visited[-1] == "synthesis_app"
    else:
        assert visited == ["app"]


@pytest.mark.parametrize("budget", [0, 7, 8])
def test_pipeline_checks_final_against_source(tmp_path: Path, settings, budget):
    from multi_agent_docs.llm.mock_client import MockLLMClient

    class RecordingLLM(MockLLMClient):
        def __init__(self):
            self.prompts = []

        def ask(self, prompt, *, system_prompt=""):
            self.prompts.append(prompt)
            return super().ask(prompt, system_prompt=system_prompt)

    source = "Строительство дома занимает 30 дней."
    path = tmp_path / "document.txt"
    path.write_text(source, encoding="utf-8")

    llm = RecordingLLM()
    result = run_document(str(path), llm, replace(settings, final_review_context_tokens=4096 + budget))
    # Исходник занимает пять токенов, готовый отчёт ещё три.
    if budget < 8:
        assert len(llm.prompts) == 4 and result.final
        assert result.final_review.status == "not_evaluated"
        assert "контекста" in result.final_review.verification_summary
        assert "Final Verification" not in result.token_usage.by_agent
        return

    last_prompt = llm.prompts[-1]

    assert source in last_prompt
    assert result.final in last_prompt
    assert result.analysis not in last_prompt
    assert (
        result.token_usage.by_agent["Final Verification"].total_tokens
        == 30
    )