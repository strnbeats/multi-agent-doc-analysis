from unittest.mock import Mock

from multi_agent_docs.models import LLMAnswer, TokenCount
from multi_agent_docs.source_audit import Issue, grounded, page_batches, review_source


def test_rejects_misattributed_quote_and_incomplete_second_evidence():
    pages = {1: "A false term", 2: "A correct term"}
    issue = Issue(page=1, quote="false term", explanation="It changes the meaning.")
    assert grounded(issue, pages)
    assert not grounded(issue.model_copy(update={"page": 2}), pages)
    assert not grounded(issue.model_copy(update={"other_page": 2}), pages)
    assert grounded(issue.model_copy(update={"other_page": 2, "other_quote": "correct term"}), pages)


def test_batches_preserve_every_page_and_split_overlong_pages():
    pages = {3: "short", 4: "two words more words", 5: "ending"}
    assert list(page_batches(pages, 10)) == [
        {3: "short"}, {4: "two words"}, {4: "more words"}, {5: "ending"},
    ]


def test_graph_passes_grounded_candidates_to_separate_review():
    import json
    pages = {1: "The paper calls it mean squared blunder."}
    issue = dict(page=1, quote="mean squared blunder", explanation="MSE means mean squared error.")
    reply = LLMAnswer(content=json.dumps({"issues": [issue]}), usage=TokenCount(total_tokens=5))
    client = Mock()
    client.ask.return_value = reply
    assert [i.quote for i in review_source(pages, client, "graph")] == [issue["quote"]]
    assert client.ask.call_count == 2
    review_payload = json.loads(client.ask.call_args.args[0])
    assert review_payload["candidates"][0]["quote"] == issue["quote"]
    assert review_payload["excerpts"][0]["page"] == 1
