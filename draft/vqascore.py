"""Run in the t2v_metrics 3.0 environment."""

import argparse
import json
from pathlib import Path


def main():
    from t2v_metrics import VQAScore

    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    scorer = VQAScore(model="clip-flant5-xxl", device=args.device)
    records = [
        json.loads(line)
        for line in (args.folder / "records.jsonl").read_text().splitlines()
    ]
    assert len({r["id"] for r in records}) == len(records) == 1600
    scores = []
    for r in records:
        out = scorer.model.forward(
            images=[str(args.folder / r["image"])], texts=[r["prompt"]]
        )
        scores.append(out.float().item())
    print("GenAI-Bench", 100 * sum(scores) / len(scores))


if __name__ == "__main__":
    main()
