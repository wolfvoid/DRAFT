"""Convert standard benchmark files and prepare the evaluator input layouts."""

import argparse
import json
import re
from pathlib import Path

from PIL import Image

from draft.prepare import rows


def prompts(task, path):
    if task == "geneval":
        yield from rows(path)
    elif task == "genai":
        for key, value in json.loads(path.read_text()).items():
            yield {
                "id": key,
                "prompt": value if isinstance(value, str) else value["prompt"],
            }
    elif task == "tiif":
        for f in sorted(path.glob("*.jsonl")):
            dim = f.stem.removesuffix("_prompts")
            for i, r in enumerate(rows(f)):
                for desc in ("short_description", "long_description"):
                    yield dict(
                        id=f"{dim}/{desc}/{i}",
                        prompt=r[desc],
                        dimension=dim,
                        index=i,
                        description=desc,
                    )
    else:
        for f in sorted(path.glob("*.txt")):
            yield dict(id=f.stem, prompt=f.read_text().strip())


def grids(path, out):
    groups = {}
    for r in rows(path / "records.jsonl"):
        groups.setdefault(r["id"], {})[r["sample"]] = path / r["image"]
    out.mkdir(parents=True, exist_ok=False)
    for key, files in groups.items():
        if not re.fullmatch(r"[\w.-]+", str(key)) or set(files) != set(range(4)):
            raise ValueError(key)
        grid = Image.new("RGB", (1024, 1024))
        for n, file in files.items():
            with Image.open(file) as im:
                assert im.size == (512, 512)
                grid.paste(im, (n % 2 * 512, n // 2 * 512))
        grid.save(out / f"{key}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["geneval", "genai", "tiif", "dpg", "grids"])
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    if a.task == "grids":
        return grids(a.input, a.output)
    records = list(prompts(a.task, a.input))
    expected = dict(geneval=553, dpg=1065, genai=1600, tiif=554)[a.task]
    if len(records) != expected or not all(
        isinstance(r["prompt"], str) and r["prompt"].strip() for r in records
    ):
        raise ValueError(f"Incomplete {a.task}: expected {expected} prompts")
    with a.output.open("x") as f:
        for r in records:
            print(json.dumps(r, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
