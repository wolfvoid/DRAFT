from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class TextNormalization:
    mean: torch.Tensor
    std: torch.Tensor
    kind: str
    version: str

    @classmethod
    def from_file(cls, path: str | Path, kind: str) -> "TextNormalization":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        node = raw["text"]
        mean, std = (
            torch.tensor(node["mean"], dtype=torch.float32),
            torch.tensor(node["std"], dtype=torch.float32),
        )
        expected = (1024,) if kind == "channel" else (1,)
        if (
            mean.shape != expected
            or std.shape != expected
            or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all()
            or (std <= 0).any()
        ):
            raise ValueError("invalid versioned T5 latent statistics")
        return cls(mean, std, kind, str(raw["version"]))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x)) / self.std.to(x)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std.to(x) + self.mean.to(x)
