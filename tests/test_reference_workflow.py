import json
from dataclasses import replace
from unittest.mock import Mock

from multi_agent_docs import bibliography
from multi_agent_docs.llm.mock_client import MockLLMClient
from multi_agent_docs.models import LLMAnswer, TokenCount
from multi_agent_docs.runner import run_document


def test_optional_reference_review(settings, tmp_path, monkeypatch):
    path = tmp_path / "paper.txt"
    path.write_text("1. Smith, A. Attention Is All You Need. arXiv:1706.03762")
    lookup = Mock(return_value={"1706.03762": dict(first_author="Ashish Vaswani",
                                                   url="https://arxiv.org/abs/1706.03762")})
    monkeypatch.setattr(bibliography, "arxiv_records", lookup)

    class Client(MockLLMClient):
        def ask(self, prompt, *, system_prompt=""):
            if system_prompt.startswith(bibliography.TASK):
                assert json.loads(prompt)[0]["registry"] == "Ashish Vaswani"
                return LLMAnswer(content='{"errors":["1706.03762","9999.9999"]}',
                                 usage=TokenCount(total_tokens=5))
            return super().ask(prompt, system_prompt=system_prompt)

    real = replace(settings, app_mode="real")
    base = run_document(str(path), Client(), real)
    lookup.assert_not_called()
    checked = run_document(str(path), Client(), replace(real, check_references=True))
    lookup.assert_called_once_with(["1706.03762"])
    assert "Smith" in checked.final and "Ashish Vaswani" in checked.final
    assert "9999.9999" not in checked.final
    assert checked.token_usage.total_tokens == base.token_usage.total_tokens + 10
    lookup.return_value = {}
    unavailable = run_document(str(path), Client(), replace(real, check_references=True))
    assert "Не удалось сверить" in unavailable.final
