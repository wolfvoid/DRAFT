"""CPU metadata and text checks only. No model forward pass."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from draft.model import DRAFT, DraftModelConfig
from draft.normalization import TextNormalization
from draft.prepare import rows
from draft.terms import apply_edit
from draft.train import control


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--eval", type=Path)
    a = parser.parse_args()
    cfg = json.loads((a.model / "config.json").read_text())
    norm = TextNormalization.from_file(a.model / cfg["normalization"], "channel")
    assert norm.mean.shape == norm.std.shape == (1024,)
    with torch.device("meta"):
        net = DRAFT(DraftModelConfig(**cfg["model"]))
    expected = dict(net.named_parameters())
    assert sum(v.numel() for v in expected.values()) == 956436736
    for name, spec in cfg["variants"].items():
        with safe_open(
            a.model / spec["weights"], framework="pt", device="cpu"
        ) as state:
            assert set(state.keys()) == set(expected)
            assert state.metadata()["variant"] == name
            for k, v in expected.items():
                assert tuple(state.get_slice(k).get_shape()) == v.shape
                assert state.get_slice(k).get_dtype() == "F32"
            print(name, len(expected), "EMA tensors")
    assert [control(i, 42).route.value for i in range(5)] == [0, 0, 1, 2, 3]
    if a.eval:
        for key, count in dict(
            teaser=21, gallery=30, edits=60, edit_prompts=15, attributes=100
        ).items():
            assert len(list(rows(a.eval / (key + ".jsonl")))) == count
        for r in rows(a.eval / "edits.jsonl"):
            assert apply_edit(r["prompt"], r["edit"])[0] != r["prompt"], r["id"]
    print("Metadata checks passed")


if __name__ == "__main__":
    main()
