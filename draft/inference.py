from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

from draft.contracts import ModelMode
from draft.data import (
    DETAIL_LENGTH,
    NORMALIZED_T5,
    PackedTextCondition,
    fixed_text_condition,
)
from draft.objectives import image_velocity_from_x, text_velocity_from_x


def _sample_noise(shape, reference: torch.Tensor, generator) -> torch.Tensor:
    if isinstance(generator, (list, tuple)):
        if len(generator) != shape[0]:
            raise ValueError("generator count must equal batch size")
        return torch.cat(
            [
                torch.randn(
                    1,
                    *shape[1:],
                    device=reference.device,
                    dtype=reference.dtype,
                    generator=item,
                )
                for item in generator
            ]
        )
    return torch.randn(
        *shape, device=reference.device, dtype=reference.dtype, generator=generator
    )


def _condition(
    prompt: torch.Tensor, prompt_mask: torch.Tensor, detail: torch.Tensor
) -> PackedTextCondition:
    return fixed_text_condition(prompt, prompt_mask, detail, None, None, NORMALIZED_T5)


def _unconditional(prompt: torch.Tensor, detail: torch.Tensor) -> PackedTextCondition:
    return _condition(
        torch.zeros_like(prompt),
        torch.zeros(prompt.shape[:2], dtype=torch.bool, device=prompt.device),
        detail,
    )


def _validate_sampling(steps: int, cfg: float, epsilon: float, solver: str) -> None:
    if type(steps) is not int or steps < 1:
        raise ValueError("sampling steps must be a positive integer")
    if solver != "euler":
        raise ValueError("sampling solver must be euler")
    if not math.isfinite(cfg) or cfg < 0:
        raise ValueError("condition CFG must be finite and nonnegative")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("sampling epsilon must be finite and positive")


def guided_visual_prediction(
    model,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
    detail: torch.Tensor,
    time: torch.Tensor,
    previous_prediction: torch.Tensor,
    condition_cfg_scale: float = 2.0,
    sampling_scale: float = 1.0,
    visual_adapter_id: str | None = None,
) -> torch.Tensor:
    conditional = _condition(prompt, prompt_mask, detail)
    kwargs = dict(
        text_time=time,
        self_cond_cfg_scale=torch.full_like(time, sampling_scale),
        self_condition=previous_prediction,
    )
    if visual_adapter_id is not None:
        kwargs["visual_adapter_id"] = visual_adapter_id
    if condition_cfg_scale == 1.0:
        return model(ModelMode.TEXT_FLOW, conditional, **kwargs).text_prediction
    unconditional = _unconditional(prompt, detail)
    uncond = model(ModelMode.TEXT_FLOW, unconditional, **kwargs).text_prediction
    cond = model(ModelMode.TEXT_FLOW, conditional, **kwargs).text_prediction
    return uncond + condition_cfg_scale * (cond - uncond)


@torch.no_grad()
def elf_text_prediction(
    model,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
    detail: torch.Tensor,
    time: torch.Tensor,
    previous_prediction: torch.Tensor,
    condition_cfg_scale: float,
    sampling_scale: float,
) -> torch.Tensor:
    return guided_visual_prediction(
        model,
        prompt,
        prompt_mask,
        detail,
        time,
        previous_prediction,
        condition_cfg_scale,
        sampling_scale,
    )


@torch.no_grad()
def sample_detail_trajectory(
    model,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
    steps: int,
    generator: torch.Generator,
    condition_cfg_scale: float = 2.0,
    sampling_scale: float = 1.0,
    endpoint_eps: float = 0.05,
    solver: str = "euler",
    *,
    capture_steps: tuple[int, ...] = (),
    prediction_fn: Callable | None = None,
) -> tuple[dict[int, torch.Tensor], torch.Tensor, int]:
    _validate_sampling(steps, condition_cfg_scale, endpoint_eps, solver)
    if not math.isfinite(sampling_scale):
        raise ValueError("self-conditioning scale must be finite")
    if any(type(index) is not int or not 0 <= index < steps for index in capture_steps):
        raise ValueError("trajectory capture step is out of range")
    predict = elf_text_prediction if prediction_fn is None else prediction_fn
    batch = prompt.shape[0]
    detail = _sample_noise((batch, DETAIL_LENGTH, prompt.shape[-1]), prompt, generator)
    previous_prediction = torch.zeros_like(detail)
    times = torch.linspace(0, 1, steps + 1, device=prompt.device)
    predictions = {}
    for index in range(steps):
        time = times[index].expand(batch)
        prediction = predict(
            model,
            prompt,
            prompt_mask,
            detail,
            time,
            previous_prediction,
            condition_cfg_scale,
            sampling_scale,
        )
        if index in capture_steps:
            predictions[index] = prediction.detach().clone()
        velocity = text_velocity_from_x(prediction, detail, time, endpoint_eps)
        detail = detail + (times[index + 1] - times[index]) * velocity
        previous_prediction = prediction
    return predictions, detail, steps * (2 if condition_cfg_scale != 1 else 1)


@torch.no_grad()
def sample_detail(
    model,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
    steps: int,
    generator: torch.Generator,
    condition_cfg_scale: float = 2.0,
    sampling_scale: float = 1.0,
    endpoint_eps: float = 0.05,
    solver: str = "euler",
) -> torch.Tensor:
    return sample_detail_trajectory(
        model,
        prompt,
        prompt_mask,
        steps,
        generator,
        condition_cfg_scale,
        sampling_scale,
        endpoint_eps,
        solver,
    )[1]


@torch.no_grad()
def sample_image(
    model,
    condition: PackedTextCondition,
    steps: int,
    generator: torch.Generator,
    condition_cfg_scale: float = 6.0,
    a_min: float = 0.05,
    solver: str = "euler",
    *,
    condition_at_step: Callable[[int], PackedTextCondition] | None = None,
    unconditional_condition: PackedTextCondition | None = None,
) -> torch.Tensor:
    _validate_sampling(steps, condition_cfg_scale, a_min, solver)
    image = (
        _sample_noise(
            (condition.latents.shape[0], 3, 512, 512), condition.latents, generator
        )
        * 2
    )
    times = torch.linspace(0, 1, steps + 1, device=condition.latents.device)
    for index in range(steps):
        current = condition if condition_at_step is None else condition_at_step(index)
        time = times[index].expand(image.shape[0])
        if condition_cfg_scale == 1.0:
            prediction = model(
                ModelMode.IMAGE_FLOW, current, image=image
            ).image_prediction
        else:
            empty = (
                unconditional_condition
                if unconditional_condition is not None
                else PackedTextCondition(
                    torch.zeros_like(current.latents),
                    torch.zeros_like(current.attention_mask),
                    current.position_ids,
                    current.prediction_mask,
                    None,
                    current.latent_space,
                )
            )
            uncond = model(ModelMode.IMAGE_FLOW, empty, image=image).image_prediction
            cond = model(ModelMode.IMAGE_FLOW, current, image=image).image_prediction
            prediction = uncond + condition_cfg_scale * (cond - uncond)
        image = image + (times[index + 1] - times[index]) * image_velocity_from_x(
            prediction, image, time, a_min=a_min
        )
    return image


@dataclass(frozen=True)
class InferenceResult:
    detail: torch.Tensor
    image: torch.Tensor


@torch.no_grad()
def generate(
    model,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    text_generator: torch.Generator,
    image_generator: torch.Generator,
    text_steps: int = 100,
    image_steps: int = 100,
    text_cfg: float = 2.0,
    image_cfg: float = 6.0,
    sampling_scale: float = 1.0,
    text_endpoint_eps: float = 0.05,
    image_a_min: float = 0.05,
    text_solver: str = "euler",
    image_solver: str = "euler",
    renderer=None,
    detail: torch.Tensor | None = None,
) -> InferenceResult:
    _validate_sampling(image_steps, image_cfg, image_a_min, image_solver)
    if detail is None:
        detail = sample_detail(
            model,
            prompt,
            prompt_mask,
            text_steps,
            text_generator,
            text_cfg,
            sampling_scale,
            text_endpoint_eps,
            text_solver,
        )
    condition = _condition(prompt, prompt_mask, detail)
    image = sample_image(
        model if renderer is None else renderer,
        condition,
        image_steps,
        image_generator,
        image_cfg,
        image_a_min,
        image_solver,
    )
    return InferenceResult(detail, image)
