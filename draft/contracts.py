from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch


class ModelMode(IntEnum):
    TEXT_FLOW = 0
    TEXT_DECODE = 1
    IMAGE_FLOW = 2


class Modality(IntEnum):
    TEXT = 0
    IMAGE = 1


class DataRoute(IntEnum):
    TEXT_DETAIL = 0
    IMAGE_CAPTION = 1
    IMAGE_PROMPT_DETAIL = 2
    IMAGE_PROMPT_ROLLOUT = 3


class TextObjective(IntEnum):
    NONE = -1
    FLOW = 0
    DECODE = 1


ROUTE_KEYS = {
    DataRoute.TEXT_DETAIL: "text_detail_draft",
    DataRoute.IMAGE_CAPTION: "image_caption_mmjit",
    DataRoute.IMAGE_PROMPT_DETAIL: "image_prompt_detail_draft",
    DataRoute.IMAGE_PROMPT_ROLLOUT: "image_prompt_rollout_draft",
}


@dataclass(frozen=True)
class ControlTuple:
    modality: Modality
    route: DataRoute
    objective: TextObjective
    step_seed: int

    def tensor(self, device: torch.device) -> torch.Tensor:
        return torch.tensor(
            [
                int(self.modality),
                int(self.route),
                int(self.objective),
                int(self.step_seed),
            ],
            dtype=torch.int64,
            device=device,
        )

    @classmethod
    def from_tensor(cls, value: torch.Tensor) -> "ControlTuple":
        if value.dtype != torch.int64 or tuple(value.shape) != (4,):
            raise ValueError("control tuple must be int64[4]")
        modality, route, objective, seed = (int(item) for item in value.cpu().tolist())
        try:
            parsed = cls(
                Modality(modality), DataRoute(route), TextObjective(objective), seed
            )
        except ValueError as error:
            raise ValueError("control tuple contains an unknown id") from error
        if parsed.modality == Modality.TEXT:
            if parsed.route != DataRoute.TEXT_DETAIL or parsed.objective not in {
                TextObjective.FLOW,
                TextObjective.DECODE,
            }:
                raise ValueError("invalid text control tuple")
        elif (
            parsed.route
            not in {
                DataRoute.IMAGE_CAPTION,
                DataRoute.IMAGE_PROMPT_DETAIL,
                DataRoute.IMAGE_PROMPT_ROLLOUT,
            }
            or parsed.objective != TextObjective.NONE
        ):
            raise ValueError("invalid image control tuple")
        return parsed
