"""Audit GenEd first-author attribution against a frozen public arXiv snapshot."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

from multi_agent_docs.llm.client import RetryingLLM, get_default_client
from multi_agent_docs.models import TokenUsage
from multi_agent_docs.source_audit import SourceAudit, pdf_pages

REGISTRY = Path(__file__).with_name("education-registry.json")
TASK = """For every reference in the supplied numbered bibliography, compare the
first author's surname with the canonical first-author surname in the supplied
arXiv registry, using the arXiv identifier without its version. Report only
verified surname mismatches. Do not treat version suffix or formatting as
an error. Return {"issues":[{"page":19,"quote":"exact copied text including the arXiv ID",
"explanation":"cited first author and actual first author"}]}. JSON only."""


def extract(pages):
    sections = {19: pages[19].split("References ", 1)[1], 20: pages[20]}
    pattern = r"(?<!\S)(\d{1,2})\.\s+([^,\d]+),\s+(.*?)(?=\s+\d{1,2}\.\s+[^,\d]+,|$)"
    records = []
    for page, section in sections.items():
        for match in re.finditer(pattern, section):
            identifier = re.search(r"arxiv\s*:\s*(\d{4}\.\d{4,5})", match[3], re.I)
            if identifier:
                records.append(dict(number=int(match[1]), page=page, surname=match[2].strip(),
                                    id=identifier[1], quote=match[0]))
    return sections, records


def name_key(name):
    latin = unicodedata.normalize("NFKD", name.casefold())
    return "".join(char for char in latin if char.isalpha())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    pages = pdf_pages(args.pdf)
    sections, records = extract(pages)
    registry = json.loads(REGISTRY.read_text())
    if len(records) != len(registry) or {r["id"] for r in records} != set(registry):
        raise ValueError("The PDF bibliography differs from the frozen registry")
    start = perf_counter()
    mismatches = [dict(r, actual=registry[r["id"]], url="https://arxiv.org/abs/" + r["id"])
                  for r in records if name_key(r["surname"]) != name_key(registry[r["id"]])]
    result = dict(entries=records, deterministic=mismatches, deterministic_seconds=perf_counter() - start)
    if args.real:
        client = get_default_client()
        start = perf_counter()
        audit = SourceAudit(TokenUsage())
        issues = audit.request(RetryingLLM(client), "Single + Registry", TASK,
                               {"pages": sections, "registry": registry}, pages)
        result["single_plus_registry"] = [i.model_dump() for i in issues]
        result.update(model=client.model, tokens=audit.usage.total_tokens, calls=audit.calls,
                      seconds=round(perf_counter()-start, 3))
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(len(records), len(mismatches), result.get("tokens"), len(result.get("single_plus_registry", [])))


if __name__ == "__main__":
    main()
