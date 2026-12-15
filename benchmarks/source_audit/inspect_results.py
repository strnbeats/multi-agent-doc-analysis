"""Find scored excerpts for human adjudication. Matching alone isn't a pass."""
import argparse
import json
from pathlib import Path

from multi_agent_docs.source_audit import normalize, pdf_pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    targets = json.loads(Path(__file__).with_name("targets.json").read_text())
    for name, items in targets.items():
        pages = pdf_pages(args.sources / f"{name}.pdf")
        for item in items:
            for page in item["pages"]:
                if normalize(item["anchor"]).casefold() not in pages[page].casefold():
                    raise ValueError(f"{name}/{item['id']} missing from physical page {page}")
    for line in args.log.read_text().splitlines():
        row = json.loads(line)
        print(row["name"], row["mode"], row["repeat"], row["calls"], row["seconds"],
              row["usage"]["total_tokens"], row.get("error", "OK"))
        for issue in row.get("issues", []):
            hits = [t["id"] for t in targets.get(row["name"], [])
                    if issue["page"] in t["pages"] and t["anchor"].casefold() in
                    normalize(issue["quote"]).casefold()]
            print(issue["page"], ",".join(hits) or "extra", issue["quote"], "—", issue["explanation"])


if __name__ == "__main__":
    main()
