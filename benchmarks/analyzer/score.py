"""Офлайн-пересчёт по сохранённым ответам и отдельной смысловой разметке."""
import json
import re
from pathlib import Path

from multi_agent_docs.agents.analyzer.tools import QUOTES

ROOT = Path(__file__).parent


def read(name):
    """Загрузить ответы, сохранив порядок исходников."""
    return [json.loads(line) for line in (ROOT / (name + ".jsonl")).read_text().splitlines()]


def score(name, rows, gold):
    """Сравнить цитаты в разделе фактов и агрегировать экспертные метки."""
    hits = count = exact = passed = missing = extra = keys = 0
    team = name.startswith("team")
    for row, item in zip(rows, gold):
        assert row["id"] == item["id"]
        body = row["output"]
        section = re.split("важные факты", body, flags=re.I)
        section = section[-1] if team else " ".join(section[1:])
        section = re.split("анализ содержания", section, flags=re.I)[0]
        if team:
            assert item["source"] == row["source"]
            quotes = [a or b for a, b in re.findall(r'«([^»«]+)»|"([^"]+)"', section)]
            _, _, _, anchors, hints, _ = item["case"].split("|")
            flat = body.casefold().replace("ё", "е").replace("2.5", "2,5")
            markers = all(any(re.search(r"(?<!\d)" + re.escape(w.casefold()) + r"(?!\d)", flat)
                              for w in group.split("/")) for group in anchors.split(";"))
            context = any(w.replace("ё", "е") in flat for w in hints.split(";"))
            passed += int(markers and context and bool(quotes) and all(q in row["source"] for q in quotes))
        else:
            quotes = [m.group()[1:-1] for m in QUOTES.finditer(section)]
            keys += len(item["key"])
            missing += len(item[name]["missing"])
            extra += len(item[name]["unsupported"])
        hits += bool(quotes)
        count += len(quotes)
        exact += sum(bool(q.strip()) and q in row["source"] for q in quotes)
    print(name, "quotes", exact, "/", count, "documents with quotes", hits,
          "excluded", sum(r["output"].count("[цитата не подтверждена]") for r in rows),
          "tokens", sum(r["tokens"] for r in rows), "tools", sum(r.get("tools", 0) for r in rows),
          "seconds", round(sum(r["seconds"] for r in rows), 2))
    if team:
        print("team checks", passed, "/", len(rows))
    else:
        print("recall", keys-missing, "/", keys, "unsupported", extra, "/", keys-missing+extra)


if __name__ == "__main__":
    review = json.loads((ROOT / "review.json").read_text())
    for version in ("before", "final", "team-before", "team-after"):
        answers = read(version)
        labels = read("team-before") if version.startswith("team") else review
        assert len(answers) == len(labels)
        score(version, answers, labels)
