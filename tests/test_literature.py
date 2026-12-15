import json
from unittest.mock import Mock

import httpx
import pytest

from multi_agent_docs import literature as lib, source_audit
from multi_agent_docs.dashboard import literature_cards
from multi_agent_docs.models import LLMAnswer, TokenCount


def test_versions_and_order():
    text = ("arXiv:1706.03762; Version 1 https://arxiv.org/pdf/1706.03762v1.pdf "
            "arxiv: 1412.6980 unrelated 1201.23456")
    assert lib.reference_ids(text) == ["1706.03762v1", "1412.6980"]


def test_arxiv_batch_does_not_substitute_other_versions(monkeypatch):
    xml = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
    <id>http://arxiv.org/abs/1706.03762v7</id><title>Attention</title>
    <author><name>Vaswani</name></author></entry></feed>"""
    get = Mock(return_value=httpx.Response(200, content=xml))
    monkeypatch.setattr(lib, "_get", get)
    monkeypatch.setattr(lib, "_next_request", 0)
    records = lib.arxiv_records(["1706.03762v1", "1706.03762"])
    assert list(records) == ["1706.03762"]
    assert records["1706.03762"]["first_author"] == "Vaswani"
    with pytest.raises(ValueError):
        lib.arxiv_records(["http://example.org"])
    assert get.call_count == 1


def test_search_escapes_results_and_handles_outage(monkeypatch):
    item = {"title": ["<script>"], "DOI": '10.1234/"><', "author": [{"family": "<img>"}]}
    get = Mock(return_value=httpx.Response(200, json={"message": {"items": [item]}}))
    monkeypatch.setattr(lib, "_get", get)
    html = literature_cards(*lib.search("example"))
    assert "&lt;script&gt;" in html and "<img>" not in html and "%22" in html
    get.side_effect = httpx.ReadTimeout("timeout")
    assert not lib.search("example")[1]


@pytest.mark.parametrize("mode", ["single", "graph"])
def test_reference_review_only_sends_ids_and_retains_source_grounding(monkeypatch, mode):
    registry = Mock(return_value={"1706.03762": {"title": "External Title"}})
    monkeypatch.setattr(source_audit, "arxiv_records", registry)
    llm = Mock()
    llm.ask.return_value = LLMAnswer(content=json.dumps({"issues": [
        dict(page=1, quote="External Title", explanation="Not in text")
    ]}), usage=TokenCount(total_tokens=5))
    pages = {1: "Private content arXiv:1706.03762"}
    assert not source_audit.review_source(pages, llm, mode)
    registry.assert_not_called()
    assert not source_audit.review_source(pages, llm, mode, focus="references")
    registry.assert_called_once_with(["1706.03762"])
    assert json.loads(llm.ask.call_args.args[0])["registry"] == registry.return_value


def test_reference_dedup_ignores_trailing_period_only_in_reference_mode():
    item = source_audit.Issue(page=20, quote="arXiv:2301.08826v1", explanation="Wrong author")
    variant = item.model_copy(update={"quote": item.quote + " ."})
    key = source_audit.finding_key
    assert key(item, "references") == key(variant, "references")
    assert key(item, "general") != key(variant, "general")
