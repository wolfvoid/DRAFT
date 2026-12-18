"""Run visual verification independently on locally joined records."""

import argparse
import json
from pathlib import Path

from draft.annotate import verify
from draft.prepare import rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--judge-url", required=True)
    ap.add_argument("--judge", default="InternVL3.5-38B")
    ap.add_argument("--field", choices=["detail", "prompt"], required=True)
    args = ap.parse_args()
    with args.output.open("x") as out:
        for row in rows(args.input):
            original = (
                row["caption"]
                if args.field == "detail"
                else row.get("caption", row.get("detail"))
            )
            if not original:
                raise ValueError("Supply the original source caption")
            ok = verify(args, args.images / row["image"], original, row[args.field])
            print(
                json.dumps(
                    dict(sample_id=row["sample_id"], field=args.field, accepted=ok)
                ),
                file=out,
                flush=True,
            )


if __name__ == "__main__":
    main()
