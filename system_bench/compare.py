"""Write paired deltas to stdout. Positive time and tokens mean extra expense."""
import csv
import json
import sys
from pathlib import Path


def load(root):
    data = json.loads((Path(root)/"summary.json").read_text())
    return {(r["case"], r["mode"]): r for r in data["rows"]}


before, after = map(load, sys.argv[1:])
if before.keys() != after.keys():
    raise ValueError("Incomplete pairs")
out = csv.writer(sys.stdout)
out.writerow(["case", "mode", "tokens_delta", "seconds_delta", "numbers_delta", "context_delta",
              "review_before", "review_after", "echo_before", "echo_after", "private_after"])
for key, old in before.items():
    new = after[key]
    if (new["source"], new["model"]) != (old["source"], old["model"]):
        raise ValueError(f"Different source or model for {key}")
    out.writerow([*key, *(round(new[k]-old[k], 3) for k in ["tokens", "seconds", "nums", "context"]),
                  old["review"], new["review"], old.get("echo"), new.get("echo"), new.get("private")])
