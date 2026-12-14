"""Метрики оценки summary: compression ratio (CR) и key-fact retention (KR)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .annotations import FixtureAnnotation, MustItem, get_annotation


def compression_ratio(summary: str, source: str) -> float:
    """CR = len(summary) / len(source) в символах."""
    if not source:
        return 0.0
    return len(summary) / len(source)


def _normalize(text: str) -> str:
    return text.casefold()


def item_covered(summary: str, item: MustItem) -> bool:
    """Пункт must-include покрыт, если найдено хотя бы одно из any_of."""
    hay = _normalize(summary)
    return any(_normalize(pat) in hay for pat in item.any_of)


def must_not_hits(summary: str, patterns: tuple[str, ...] | list[str]) -> list[str]:
    hay = _normalize(summary)
    return [p for p in patterns if _normalize(p) in hay]


def count_sentences(text: str) -> int:
    """Грубая оценка числа предложений (для контракта 2–4)."""
    parts = re.split(r"[.!?…]+", text.strip())
    return len([p for p in parts if p.strip()])


@dataclass
class ScoreResult:
    fixture_id: str
    source_len: int
    summary_len: int
    cr: float
    kr: float
    covered: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    must_not_violations: list[str] = field(default_factory=list)
    sentence_count: int = 0
    passed: bool = False
    notes: str = ""

    @property
    def cr_ok(self) -> bool:
        return 0.08 <= self.cr <= 0.50

    @property
    def kr_ok(self) -> bool:
        return self.kr >= 75.0

    @property
    def length_ok(self) -> bool:
        return 2 <= self.sentence_count <= 4


def score_summary(
    summary: str,
    source: str,
    annotation: FixtureAnnotation | None = None,
    fixture_id: str | None = None,
) -> ScoreResult:
    """Посчитать CR/KR и флаги must-not для одной фикстуры."""
    if annotation is None:
        if fixture_id is None:
            raise ValueError("Нужен annotation или fixture_id")
        annotation = get_annotation(fixture_id)

    covered: list[str] = []
    missing: list[str] = []
    for item in annotation.must_include:
        if item_covered(summary, item):
            covered.append(item.id)
        else:
            missing.append(item.id)

    total = len(annotation.must_include) or 1
    kr = 100.0 * len(covered) / total
    violations = must_not_hits(summary, tuple(annotation.must_not))
    cr = compression_ratio(summary, source)
    sentences = count_sentences(summary)

    result = ScoreResult(
        fixture_id=annotation.fixture_id,
        source_len=len(source),
        summary_len=len(summary),
        cr=cr,
        kr=kr,
        covered=covered,
        missing=missing,
        must_not_violations=violations,
        sentence_count=sentences,
    )
    result.passed = (
        result.kr_ok
        and not result.must_not_violations
        and result.cr_ok
        and result.length_ok
    )
    if not result.passed:
        reasons = []
        if not result.kr_ok:
            reasons.append(f"KR={kr:.0f}%<75%")
        if result.must_not_violations:
            reasons.append("must-not:" + ",".join(result.must_not_violations))
        if not result.cr_ok:
            reasons.append(f"CR={cr:.2f} out of corridor")
        if not result.length_ok:
            reasons.append(f"sentences={sentences} (need 2–4)")
        result.notes = "; ".join(reasons)
    return result


def aggregate_scores(scores: list[ScoreResult]) -> dict[str, float | int]:
    if not scores:
        return {"n": 0, "pass": 0, "avg_cr": 0.0, "avg_kr": 0.0, "pass_rate": 0.0}
    n = len(scores)
    passed = sum(1 for s in scores if s.passed)
    return {
        "n": n,
        "pass": passed,
        "avg_cr": sum(s.cr for s in scores) / n,
        "avg_kr": sum(s.kr for s in scores) / n,
        "pass_rate": 100.0 * passed / n,
    }
