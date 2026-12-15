"""Run three matched first-author reviews on preselected bibliography pages."""
import json
import sys
from pathlib import Path
from time import perf_counter
from multi_agent_docs.bibliography import excerpts, review
from multi_agent_docs.literature import arxiv_records
from multi_agent_docs.llm.client import get_default_client
from multi_agent_docs.models import TokenUsage
from multi_agent_docs.source_audit import SourceAudit, pdf_pages

CASES = {"education": ([19, 20], json.loads(Path(__file__).with_name("education-registry.json").read_text())),
         "adam": ([9], dict(zip(["1207.0580","1301.3584","1206.1106","1212.5701"],
                                ["Hinton","Pascanu","Schaul","Zeiler"]))),
         "transformer": ([10], {"1607.06450":"Ba","1601.06733":"Cheng","1610.02357":"Chollet"})}
BAD = set("2102.09365 2212.01020 2206.03220 2112.01242 2309.13053 2306.03358 2305.00280 2301.08826 2309.17421 2305.02201 2009.11100".split())


def main(folder, output):
    client = get_default_client()
    for name, (numbers, authors) in CASES.items():
        pages = pdf_pages(folder / (name + ".pdf"))
        items = {k:v for k,v in excerpts({p:pages[p] for p in numbers}).items()
                 if k.split("v")[0] in authors}
        assert len(items) == len(authors)
        start = perf_counter()
        registry = arxiv_records(list(items))
        lookup = perf_counter()-start
        assert registry.keys() == items.keys(), (name, registry.keys())
        for key, data in registry.items():
            assert data["first_author"].casefold().endswith(authors[key.split("v")[0]].casefold()), data
        for arm in ("blind", "single", "graph"):
            audit = SourceAudit(TokenUsage())
            start = perf_counter()
            found = review(items, None if arm == "blind" else registry, client, audit,
                           "graph" if arm == "graph" else "single")
            elapsed = perf_counter()-start
            gold = BAD.intersection(authors)
            predicted = {k.split("v")[0] for k in found}
            row = dict(name=name, arm=arm, model=client.model, tp=len(gold & predicted),
                       fp=len(predicted-gold), fn=len(gold-predicted), calls=audit.calls,
                       tokens=audit.usage.total_tokens, seconds=round(elapsed,2),
                       lookup_seconds=round(lookup,2) if arm != "blind" else 0,
                       issues={k:i.model_dump() for k,i in found.items()}, registry=registry, items=items)
            print(list(row.values())[:10], flush=True)
            with output.open("a") as out:
                print(json.dumps(row,ensure_ascii=False), file=out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
