"""Pair reports by source, score required markers and prepare independent review."""
import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from statistics import mean

CASES = Path(__file__).with_name("cases.json")
MODES = ("single", "before", "after")


def missing(text, patterns):
    # Don't give credit for numbers repeated only in the warning appendix.
    body = text.partition("## Обязательные замечания Fact Checker")[0].casefold().replace("ё", "е")
    return [p for p in patterns if not re.search(r"(?<!\d)(?:" + p + r")(?!\d)", body)]


def collect(root, cases_file=CASES):
    cases = json.loads(cases_file.read_text(encoding="utf-8"))
    digest = hashlib.sha256(cases_file.read_bytes()).hexdigest()
    data = {}
    models = set()
    for version in ("before", "after"):
        metadata = None
        for line in (root / f"{version}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if metadata is None:
                metadata = row["meta"]
            if row["meta"] != metadata or metadata["corpus"] != digest:
                raise ValueError("Mixed revisions or changed reference data")
            models.add(metadata["model"])
            if row["mode"] == "single" and version == "before":
                mode = "single"
            elif row["mode"] == "graph":
                mode = version
            else:
                raise ValueError("Unexpected mode")
            key = row["id"], mode
            if key in data:
                raise ValueError(f"Duplicate observation {key}")
            data[key] = row
    if len(models) != 1 or len(data) != len(cases) * 3:
        raise ValueError("Incomplete run or different model")
    for case in cases:
        key = case["id"]
        group = [data[key, mode] for mode in MODES]
        if len({r["source"] for r in group}) != 1:
            raise ValueError(f"Different source {key}")
        for mode, row in zip(MODES, group):
            result = row["result"]
            usage = result["token_usage"]
            stages = [event["stage"] for event in row["events"]]
            absent = missing(result["final"], case["required"])
            yield dict(id=key, group=case["group"], mode=mode,
                       route="single" if mode == "single" else "verbatim" if "Verbatim" in stages
                       else "chunks" if "Reduce" in stages else "full",
                       passed=int(not absent), missing=", ".join(absent),
                       status=(result.get("final_review") or {}).get("status", ""),
                       tokens=usage["total_tokens"], seconds=row["seconds"],
                       verifier=usage.get("by_agent", {}).get("Final Verification", {}).get("total_tokens", 0),
                       source=row["source"], reference=case["rubric"], report=result["final"])


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                             else v for k, v in row.items()})


def blind(root, records):
    for reviewer in (1, 2):
        rng = random.Random(951 + reviewer)
        order = records.copy()
        rng.shuffle(order)
        forms, key = [], []
        for i, row in enumerate(order, 1):
            ident = f"{reviewer}-{i:02d}"
            key.append(dict(code=ident, id=row["id"], mode=row["mode"]))
            forms.append({"Код": ident, "Источник": row["source"], "Эталон": row["reference"],
                          "Ответ": row["report"], "Точность 0–2": "", "Полнота 0–2": "", "Комментарий": ""})
        # Never overwrite a completed form or change the corresponding key.
        path = root / f"blind{reviewer}.csv"
        if not path.exists():
            write_csv(root / f"key{reviewer}.csv", key)
            write_csv(path, forms)


def main(root, cases_file=CASES):
    records = list(collect(root, cases_file))
    write_csv(root / "results.csv", records)
    blind(root, records)
    table = []
    for group in ("all", "simple", "control", "risk", "conflict"):
        for mode in MODES:
            rows = [r for r in records if r["mode"] == mode and group in ("all", r["group"])]
            table.append(dict(group=group, mode=mode, n=len(rows),
                              passed=sum(r["passed"] for r in rows),
                              needs_review=sum(r["status"] == "needs_review" for r in rows) if mode != "single" else "",
                              not_evaluated=sum(r["status"] == "not_evaluated" for r in rows) if mode != "single" else "",
                              tokens=sum(r["tokens"] for r in rows),
                              verification=sum(r["verifier"] for r in rows),
                              seconds=round(sum(r["seconds"] for r in rows), 3),
                              mean_seconds=round(mean(r["seconds"] for r in rows), 3)))
    write_csv(root / "summary.csv", table)
    for row in table:
        print(*row.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cases", type=Path, default=CASES)
    args = parser.parse_args()
    main(args.root, args.cases)
