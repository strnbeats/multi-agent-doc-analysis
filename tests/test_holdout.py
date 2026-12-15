import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.holdout.compare import blind, collect, missing
from benchmarks.holdout.run import corpus


def test_markers_cannot_be_credited_from_warnings_or_larger_numbers():
    assert missing("174 места.\n## Обязательные замечания Fact Checker\n74 места.", ["74"]) == ["74"]
    assert missing("Передано 74 места.", ["74"]) == []


def test_two_disjoint_sets_have_stable_ids_and_complete_records():
    folder = Path(__file__).parents[1] / "benchmarks/holdout"
    cases = corpus()
    validation = corpus(folder / "validation.json")
    assert len({key for key, _ in cases + validation}) == len(cases + validation) == 18
    assert len({text for _, text in cases + validation}) == 18
    assert dict(cases)["distance"].count("внёс отметку в журнал.") == 32


def test_compare_pairs_sources_and_preserves_blind_grades(tmp_path):
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([dict(id="one", source="Text", group="risk", required=["Text"], rubric="Text")]))
    meta = dict(corpus=hashlib.sha256(cases.read_bytes()).hexdigest(), model="test")
    row = dict(id="one", mode="graph", result=dict(final="Text", token_usage=dict(total_tokens=5)),
               meta=meta, source="Text", events=[], seconds=1)
    (tmp_path / "before.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(dict(row, mode="single")))
    path = tmp_path / "after.jsonl"
    path.write_text(json.dumps(row))
    records = list(collect(tmp_path, cases))
    assert [r["mode"] for r in records] == ["single", "before", "after"]
    blind(tmp_path, records)
    form = tmp_path / "blind1.csv"
    form.write_text("graded")
    blind(tmp_path, records)
    assert form.read_text() == "graded"
    path.write_text(json.dumps(dict(row, source="another text")))
    with pytest.raises(ValueError, match="Different source"):
        list(collect(tmp_path, cases))
