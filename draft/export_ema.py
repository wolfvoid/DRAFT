"""Export a trusted full checkpoint written by draft.train for inference."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from draft.model import DRAFT, DraftModelConfig
from draft.normalization import TextNormalization


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--template", required=True, type=Path)
    p.add_argument("--variant", required=True, choices=["draft", "draft_r"])
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    config = json.loads((args.template / "config.json").read_text())
    norm = args.template / config["normalization"]
    TextNormalization.from_file(norm, "channel")
    weights = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    with torch.device("meta"):
        net = DRAFT(DraftModelConfig(**config["model"]))
    values = weights["ema"]
    net.load_state_dict(values, strict=True, assign=True)
    if any(v.dtype != torch.float32 or not v.is_contiguous() for v in values.values()):
        raise ValueError("Expected contiguous FP32 EMA")
    step = int(weights["step"])
    variant = args.variant
    spec = config["variants"][variant]
    spec["weights"] = f"{variant}_{step}_ema.safetensors"
    config["variants"] = {variant: spec}
    config["normalization"] = "normalization.json"
    args.out.mkdir(parents=True, exist_ok=False)
    save_file(
        values,
        args.out / spec["weights"],
        metadata={"variant": variant, "step": str(step)},
    )
    (args.out / "normalization.json").write_bytes(norm.read_bytes())
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
