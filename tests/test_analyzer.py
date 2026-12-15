import json
from unittest.mock import Mock

import pytest
from gigachat.models import Messages

from multi_agent_docs.agents.analyzer import analyzer
from multi_agent_docs.agents.analyzer.tools import invalid_quotes, verify_quotes
from multi_agent_docs.llm.client import RetryingLLM, ToolTurn
from multi_agent_docs.models import LLMAnswer, TokenCount, TokenUsage


def invoke(llm):
    """Проверить также изоляцию и накопление статистики узла."""
    usage = TokenUsage()
    usage.add("Summary", TokenCount(total_tokens=7))
    res = analyzer(dict(text="На июнь запланировано 12 поездок.", llm=llm, token_usage=usage))
    assert usage.total_tokens == 7
    assert res["token_usage"].by_agent["Summary"].total_tokens == 7
    assert res["token_usage"].total_tokens == 13
    return res["analysis"]


@pytest.mark.parametrize("quote", ["", " ", "на июнь", "На ... 12", "13 поездок", "12 дней"])
def test_strict_quotes(quote):
    assert verify_quotes("На июнь запланировано 12 поездок.", [quote]) == {"matches": [False]}


def test_nested_and_mixed_quotes():
    assert invalid_quotes("ООО «Дуб»", '«ИП «Дуб»» “Дуб” "Ёлка"') == ["ИП «Дуб»", "Ёлка"]
    assert "error" in verify_quotes("текст", [3])


@pytest.mark.parametrize("second", ["«12 поездок»", "«99 поездок» и «12 поездок»"])
def test_single_repair(second):
    llm = Mock()
    llm.ask.side_effect = [LLMAnswer(content=s, usage=TokenCount(total_tokens=3))
                           for s in ["«13 поездок»", second]]
    result = invoke(llm)
    assert "«12 поездок»" in result and "99" not in result
    assert llm.ask.call_count == 2


def test_native_tool_history():
    class Native:
        def tool_turn(self, request):
            if request.function_call == "auto":
                msg = Messages(role="assistant", content="", functions_state_id="saved",
                               function_call={"name": "verify_quotes", "arguments": {
                                   "source": "99 поездок", "quotes": ["99 поездок", "12 поездок"]}})
            else:
                assert request.function_call == "none"
                assert request.messages[-2].functions_state_id == "saved"
                assert request.messages[-1].role == "function"
                assert json.loads(request.messages[-1].content)["matches"] == [False, True]
                msg = Messages(role="assistant", content="[План] «12 поездок»")
            return ToolTurn(msg, TokenCount(total_tokens=3))

    wrapped = RetryingLLM(Native())
    assert invoke(wrapped) == "[План] «12 поездок»"
    assert wrapped.retries == 0


def test_repeated_tool_request_cannot_become_document_content():
    from multi_agent_docs.errors import PipelineError

    class RepeatingClient:
        def __init__(self):
            self.calls = []

        def tool_turn(self, request):
            self.calls.append(request.function_call)
            message = Messages(role="assistant", content="", function_call={
                "name": "verify_quotes", "arguments": {"quotes": ["12 поездок"]},
            })
            return ToolTurn(message, TokenCount(total_tokens=3))

    client = RepeatingClient()
    with pytest.raises(PipelineError, match="после проверки цитат"):
        invoke(RetryingLLM(client))
    assert client.calls == ["auto", "none"]
