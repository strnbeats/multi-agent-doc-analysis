#!/usr/bin/env python3
"""Прогон всех фикстур 01–26: таблица CR/KR и запись reports/."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from summary_agent.agent import summarize  # noqa: E402
from summary_agent.annotations import ANNOTATIONS, list_fixture_ids  # noqa: E402
from summary_agent.metrics import ScoreResult, aggregate_scores, score_summary  # noqa: E402
from summary_agent.prompts import WINNER_PROMPT_ID  # noqa: E402


def load_fixture(datasets_dir: Path, filename: str) -> str:
    path = datasets_dir / filename
    return path.read_text(encoding="utf-8")


def format_table(scores: list[ScoreResult]) -> str:
    header = (
        f"{'ID':<4} {'pass':<5} {'CR':>6} {'KR%':>6} "
        f"{'sent':>4} {'src':>5} {'sum':>5} notes"
    )
    lines = [header, "-" * len(header)]
    for s in scores:
        flag = "OK" if s.passed else "FAIL"
        notes = s.notes or ("missing:" + ",".join(s.missing) if s.missing else "")
        lines.append(
            f"{s.fixture_id:<4} {flag:<5} {s.cr:6.3f} {s.kr:6.1f} "
            f"{s.sentence_count:4d} {s.source_len:5d} {s.summary_len:5d} {notes}"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Eval агента summary на фикстурах 01–26")
    parser.add_argument(
        "--mode",
        choices=("auto", "mock", "gigachat"),
        default="auto",
        help="auto: GigaChat если есть credentials, иначе mock",
    )
    parser.add_argument(
        "--prompt",
        default=WINNER_PROMPT_ID,
        help="Вариант промпта A–D (для live; mock всегда эталон под B)",
    )
    parser.add_argument(
        "--datasets",
        type=Path,
        default=ROOT / "data" / "datasets",
        help="Каталог с txt-фикстурами",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "reports",
        help="Куда писать отчёты",
    )
    parser.add_argument(
        "--ids",
        nargs="*",
        default=None,
        help="Подмножество id (например 11 14 20)",
    )
    args = parser.parse_args()

    ids = args.ids or list_fixture_ids()
    scores: list[ScoreResult] = []
    details: list[dict] = []

    for fid in ids:
        ann = ANNOTATIONS[fid.zfill(2) if fid.isdigit() else fid]
        source = load_fixture(args.datasets, ann.filename)
        summary = summarize(
            source,
            mode=args.mode,
            prompt_variant=args.prompt,
            fixture_id=ann.fixture_id,
        )
        result = score_summary(summary, source, annotation=ann)
        scores.append(result)
        details.append(
            {
                "fixture_id": ann.fixture_id,
                "filename": ann.filename,
                "criteria": ann.criteria,
                "summary": summary,
                "cr": round(result.cr, 4),
                "kr": round(result.kr, 2),
                "covered": result.covered,
                "missing": result.missing,
                "must_not_violations": result.must_not_violations,
                "sentence_count": result.sentence_count,
                "passed": result.passed,
                "notes": result.notes,
            }
        )

    agg = aggregate_scores(scores)
    table = format_table(scores)
    print(table)
    print()
    print(
        f"Итого: {agg['pass']}/{agg['n']} pass "
        f"({agg['pass_rate']:.1f}%), "
        f"avg CR={agg['avg_cr']:.3f}, avg KR={agg['avg_kr']:.1f}%"
    )
    print(f"Режим: {args.mode}, промпт: {args.prompt}")

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    md_path = args.out / f"eval-{args.mode}-{stamp}.md"
    json_path = args.out / f"eval-{args.mode}-{stamp}.json"
    latest_md = args.out / "eval-latest.md"
    latest_json = args.out / "eval-latest.json"

    md_body = "\n".join(
        [
            "# Отчёт eval summary",
            "",
            f"- Время (UTC): `{stamp}`",
            f"- Режим: `{args.mode}`",
            f"- Промпт: `{args.prompt}`",
            f"- Pass: **{agg['pass']}/{agg['n']}** ({agg['pass_rate']:.1f}%)",
            f"- Средний CR: **{agg['avg_cr']:.3f}** (коридор ориентира 0,12–0,40)",
            f"- Средний KR: **{agg['avg_kr']:.1f}%** (цель ≥ 75%)",
            "",
            "## Таблица",
            "",
            "```",
            table,
            "```",
            "",
            "## Кратко по провалам",
            "",
        ]
    )
    fails = [d for d in details if not d["passed"]]
    if not fails:
        md_body += "Провалов нет.\n"
    else:
        for d in fails:
            md_body += (
                f"- `{d['fixture_id']}`: {d['notes'] or 'fail'} "
                f"(missing={d['missing']})\n"
            )

    md_path.write_text(md_body, encoding="utf-8")
    latest_md.write_text(md_body, encoding="utf-8")

    payload = {
        "stamp_utc": stamp,
        "mode": args.mode,
        "prompt": args.prompt,
        "aggregate": agg,
        "fixtures": details,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Записано: {md_path}")
    print(f"Записано: {json_path}")
    print(f"Актуальные копии: {latest_md.name}, {latest_json.name}")
    return 0 if agg["pass"] == agg["n"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
