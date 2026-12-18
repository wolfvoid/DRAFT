"""Fill missing validation fields from an authorized, indexed reference bank."""

import argparse
import json
from pathlib import Path


def load(file):
    entries = {}
    with file.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["index"]
            if type(key) is not int or key in entries:
                raise ValueError(f"Invalid or repeated index {key}")
            entries[key] = row
    if set(entries) != set(range(512)):
        raise ValueError("Expected indices 0 to 511")
    return entries


def restore(labels, originals):
    public, licensed = load(labels), load(originals)
    for i in range(512):
        r = dict(public[i])
        x = licensed[i]
        if r["source"] != x["source"] or (
            r["sample_id"] is not None and r["sample_id"] != x["sample_id"]
        ):
            raise ValueError(f"Source or ID mismatch at index {i}")
        for field in ("sample_id", "prompt", "reference"):
            v = x.get(field)
            if r[field] is None:
                r[field] = v
            elif v is not None and r[field] != v:
                raise ValueError(f"Field mismatch at index {i} ({field})")
            if not isinstance(r[field], str) or not r[field].strip():
                raise ValueError(f"Missing {field} at index {i}")
        yield r


def main():
    parser = argparse.ArgumentParser()
    for key in ["labels", "originals", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    checked = list(restore(a.labels, a.originals))
    with a.output.open("x") as stream:
        for row in checked:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
