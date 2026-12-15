"""Six additional end-to-end runs on the fixtures checked by offline.py."""
import json
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from live import Meter, PRIVATE, Progress, Settings, get_default_client, run_document
from offline import formats, load_document


def main(out):
    settings = replace(Settings.from_env(), app_mode="real", gigachat_credentials=PRIVATE,
                       chunk_target_tokens=850, chunk_overlap_tokens=40)
    seen = {r["case"] for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    with tempfile.TemporaryDirectory() as tmp, out.open("a", encoding="utf8") as file:
        root = Path(tmp)
        formats(root)
        for path in sorted(root.glob("table.*")):
            name = "table" + path.suffix
            if name in seen:
                continue
            client = Meter(get_default_client())
            p = Progress()
            source = load_document(str(path))
            start = time.perf_counter()
            with p.track():
                result = run_document(str(path), client, settings).model_dump(mode="json")
            row = dict(case=name, mode="graph", model=settings.gigachat_model, chars=len(source),
                       source=source, result=result, seconds=round(time.perf_counter()-start, 3),
                       calls=client.calls, counts=client.counts, tokens=client.tokens,
                       flags=sorted(client.flags), events=p.snapshot())
            print(json.dumps(row, ensure_ascii=False), file=file, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
