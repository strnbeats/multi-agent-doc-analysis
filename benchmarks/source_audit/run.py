"""Compare the same GigaChat source audit task on complete public PDFs."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import subprocess
from time import perf_counter

from multi_agent_docs.llm.client import get_default_client
from multi_agent_docs.models import TokenUsage
from multi_agent_docs.source_audit import SourceAudit, pdf_pages, review_source


ARTICLES = {
    "gan": "2501.11218v1", "adam": "1412.6980v1", "transformer": "1706.03762v1",
    "education": "2311.10732v1",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--focus", choices=("general", "terminology"), default="general")
    parser.add_argument("--article", choices=ARTICLES, action="append")
    args = parser.parse_args()
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    client = get_default_client()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    done = set()
    if args.log.exists():
        for line in args.log.read_text().splitlines():
            row = json.loads(line)
            if row["revision"] != revision or row["model"] != client.model or row.get("focus", "general") != args.focus:
                raise ValueError("Use a new log for a different version or model")
            if "issues" in row:
                done.add((row["article"], row["mode"], row["repeat"], row["sha256"]))
    with args.log.open("a", encoding="utf-8") as log:
        for repeat in range(1, args.repeat + 1):
            selected = ((name, article) for name, article in ARTICLES.items()
                        if args.article is None or name in args.article)
            for index, (name, article) in enumerate(selected):
                path = args.sources / f"{name}.pdf"
                pages = pdf_pages(path)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                for mode in (("single", "graph") if (repeat + index) % 2 else ("graph", "single")):
                    if (article, mode, repeat, digest) in done:
                        continue
                    audit = SourceAudit(TokenUsage())
                    row = dict(name=name, article=article, mode=mode, repeat=repeat, revision=revision,
                               model=client.model, focus=args.focus, sha256=digest, pages=len(pages))
                    start = perf_counter()
                    try:
                        row["issues"] = [i.model_dump() for i in review_source(pages, client, mode, audit, focus=args.focus)]
                    except Exception as error:
                        row["error"] = type(error).__name__
                    row.update(usage=audit.usage.model_dump(), calls=audit.calls,
                               seconds=round(perf_counter()-start, 3))
                    print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
                    print(name, mode, repeat, row["usage"]["total_tokens"], row.get("error", len(row.get("issues", []))), flush=True)


if __name__ == "__main__":
    main()
