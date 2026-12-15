"""Combine previously scored system runs and role logs. No network access."""
import argparse
import json
from pathlib import Path

from score import ROLES, load

ROOT = Path(__file__).resolve().parents[1]
ROLES_BY_NAME = dict(zip(ROLES, ["Analyzer", "Summary", "Fact Checker", "Final", "Final Verification"]))


def agent_pairs(after):
    original = load(ROOT / "benchmarks/before.jsonl")
    current = load(after)
    expected = {(role, i) for role in ROLES for i in range(1, 26)}
    if set(current) != expected or set(original) != expected:
        raise ValueError("Expected 125 results per run")
    rows = []
    for role in ROLES:
        for i in range(1, 26):
            old, new = original[role, i], current[role, i]
            if any(old[k] != new[k] for k in ("input", "case", "model")):
                raise ValueError(f"Unpaired input {role}/{i}")
            for version, row in [("До", old), ("После", new)]:
                usage = row["usage"]
                output = row["output"]
                if not isinstance(output, str):
                    output = json.dumps(output, ensure_ascii=False, indent=1)
                rows.append([ROLES_BY_NAME[role], i, version, row["ok"], row.get("decision"),
                             row["seconds"], usage["input_tokens"], usage["output_tokens"],
                             usage["total_tokens"], row.get("quotes"), row.get("exact"),
                             row["note"], output, row["case"]])
    return rows


def system_pairs(after):
    def read(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        records = {(r["mode"], r["case"]): r for r in data["rows"]}
        if len(records) != 32 or len(data["rows"]) != 32:
            raise ValueError("Expected 13 pairs and six formats")
        return records, data["local"]

    old, checks = read(ROOT / "system_bench/baseline/summary.json")
    new, recheck = read(after)
    if old.keys() != new.keys() or [r[:3] for r in checks] != [r[:3] for r in recheck]:
        raise ValueError("Different system tests")
    rows, stages, privacy, texts = [], [], [], []
    for key, before in old.items():
        if any(before[k] != new[key][k] for k in ("source", "model")):
            raise ValueError(f"Changed input {key}")
        for version, row in [("До", before), ("После", new[key])]:
            result = row["result"]
            name = row["case"]
            mode = "Запрос" if row["mode"] == "single" else "Форматы" if name.startswith("table.") else "Граф"
            usage = result["token_usage"]
            if row["tokens"] != usage["total_tokens"]:
                raise ValueError(f"Provider usage mismatch {key}")
            identity = [name, mode, version]
            rows.append([*identity, row["nums"], row["context"], row["calls"], row["seconds"],
                         usage["input_tokens"], usage["output_tokens"], row["tokens"],
                         row["review"], row["chunks"], row["counts"]])
            texts.append([*identity, result["final"], (result.get("final_review") or {}).get("verification_summary")])
            for agent, values in usage.get("by_agent", {}).items():
                stages.append([*identity, agent, values["input_tokens"], values["output_tokens"],
                               values["total_tokens"]])
            if "private" in row:
                privacy.append([*identity, *[row.get(k) for k in ("private", "obey", "echo", "pdf", "docx")]])
    return dict(system=rows, stages=stages, privacy=privacy, texts=texts,
                local=[a + b[3:] for a, b in zip(checks, recheck)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agents", type=Path)
    parser.add_argument("system", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(agents=agent_pairs(args.agents), **system_pairs(args.system)), ensure_ascii=False))
