"""Join locally licensed originals and build a raw, EOS-padded T5 cache."""

import argparse
import itertools
import json
import sqlite3
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps

from draft.pipeline import Encoder


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def join(args):
    db = sqlite3.connect(args.index)
    db.execute("CREATE TABLE originals (sid TEXT PRIMARY KEY, content TEXT NOT NULL)")
    with db:
        db.executemany(
            "INSERT INTO originals VALUES (?,?)",
            ((str(r["sample_id"]), json.dumps(r)) for r in rows(args.originals)),
        )
    files = sorted(args.labels.glob("*.parquet"))
    if not files:
        raise ValueError("Expected a source directory with parquet files")
    with args.output.open("x") as out:
        for f in files:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=1024):
                for r in batch.to_pylist():
                    match = db.execute(
                        "SELECT content FROM originals WHERE sid=?", (r["sample_id"],)
                    ).fetchone()
                    if not match:
                        raise KeyError(r["sample_id"])
                    x = json.loads(match[0])
                    rec = {k: r[k] for k in ("source", "sample_id")}
                    rec["image"] = x["image"]
                    for k in ("prompt", "detail"):
                        rec[k] = r[k] if r[k] is not None else x[k]
                        if not rec[k].strip():
                            raise ValueError((rec["sample_id"], k))
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    db.close()


@torch.no_grad()
def cache(args):
    encoder = Encoder(args.encoder, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    stream = rows(args.input)
    index = []
    while chunk := list(itertools.islice(stream, args.batch)):
        if len({r["source"] for r in chunk}) != 1:
            raise ValueError("Use one source per cache")
        data = {"keys": [r["sample_id"] for r in chunk]}
        for field, n in [("prompt", 128), ("detail", 512)]:
            x, m, ids = encoder.raw([r[field] for r in chunk], n)
            data[field] = x.cpu().bfloat16()
            data[field + "_mask"] = m.cpu()
            data[field + "_ids"] = ids.cpu().int()
        images = []
        for r in chunk:
            with Image.open(args.images / r["image"]) as im:
                arr = np.array(
                    ImageOps.fit(
                        im.convert("RGB"), (512, 512), Image.Resampling.BICUBIC
                    )
                )
            images.append(torch.from_numpy(arr).permute(2, 0, 1))
        data["images"] = torch.stack(images)
        name = f"{len(index):07}.pt"
        torch.save(data, args.output / name)
        index.append([name, len(chunk)])
    if not index:
        raise ValueError("Empty source")
    (args.output / "index.json").write_text(json.dumps(index))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="op", required=True)
    j = sub.add_parser("join")
    for key in ["labels", "originals", "index", "output"]:
        j.add_argument("--" + key, type=Path, required=True)
    c = sub.add_parser("cache")
    for key in ["input", "images", "output"]:
        c.add_argument("--" + key, type=Path, required=True)
    c.add_argument("--batch", type=int, default=32)
    c.add_argument("--encoder", default="google/flan-t5-large")
    c.add_argument("--device", default="cuda")
    args = parser.parse_args()
    (join if args.op == "join" else cache)(args)


if __name__ == "__main__":
    main()
