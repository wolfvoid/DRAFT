from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch

from draft.geometry import DETAIL_LENGTH, PROMPT_LENGTH, TEXT_LENGTH

DATASET_NAMES = (
    "cc12m",
    "blip3o",
    "dalle3",
    "sharegpt4o",
    "synthetic",
    "fine_t2i",
    "journeydb",
    "flux_reason_6m",
)
RAW_T5 = "raw_t5"
NORMALIZED_T5 = "normalized_t5"
EOS_TOKEN_ID = 1


@dataclass(frozen=True)
class PairedRowRef:
    dataset_id: int
    chunk_id: int
    row_id: int


@dataclass
class PackedTextCondition:
    latents: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    prediction_mask: torch.Tensor
    token_ids: torch.Tensor | None
    latent_space: str


@dataclass
class RouteBatch:
    keys: list[str]
    condition: PackedTextCondition
    images: torch.Tensor | None

    def to(self, device: torch.device) -> "RouteBatch":
        condition = PackedTextCondition(
            self.condition.latents.to(device),
            self.condition.attention_mask.to(device),
            self.condition.position_ids.to(device),
            self.condition.prediction_mask.to(device),
            None
            if self.condition.token_ids is None
            else self.condition.token_ids.to(device),
            self.condition.latent_space,
        )
        return RouteBatch(
            self.keys,
            condition,
            None if self.images is None else self.images.to(device),
        )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fixed_text_condition(
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
    detail: torch.Tensor,
    detail_mask: torch.Tensor | None,
    token_ids: torch.Tensor | None,
    expected_space: str = NORMALIZED_T5,
) -> PackedTextCondition:
    if (
        prompt.ndim != 3
        or detail.ndim != 3
        or prompt.shape[1:] != (PROMPT_LENGTH, 1024)
        or detail.shape[1:] != (DETAIL_LENGTH, 1024)
        or prompt.shape[0] != detail.shape[0]
    ):
        raise ValueError(
            f"text canvas requires [B,{PROMPT_LENGTH},1024] prompt and [B,{DETAIL_LENGTH},1024] detail"
        )
    if prompt_mask.shape != prompt.shape[:2]:
        raise ValueError("prompt mask shape mismatch")
    if detail_mask is not None and detail_mask.shape != detail.shape[:2]:
        raise ValueError("detail mask shape mismatch")
    if token_ids is not None and token_ids.shape != detail.shape[:2]:
        raise ValueError("detail token IDs shape mismatch")
    batch = prompt.shape[0]
    latents = torch.cat((prompt, detail), 1)
    attention_mask = torch.cat(
        (
            prompt_mask.bool(),
            torch.ones(batch, DETAIL_LENGTH, dtype=torch.bool, device=prompt.device),
        ),
        1,
    )
    position_ids = torch.arange(TEXT_LENGTH, device=prompt.device).expand(batch, -1)
    prediction_mask = torch.zeros(
        batch, TEXT_LENGTH, dtype=torch.bool, device=prompt.device
    )
    if detail_mask is not None:
        prediction_mask[:, PROMPT_LENGTH:] = detail_mask.bool()
    ids = (
        None
        if token_ids is None
        else torch.cat(
            (
                torch.zeros(
                    batch, PROMPT_LENGTH, dtype=torch.long, device=prompt.device
                ),
                token_ids.long(),
            ),
            1,
        )
    )
    return PackedTextCondition(
        latents, attention_mask, position_ids, prediction_mask, ids, expected_space
    )
