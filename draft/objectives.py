from __future__ import annotations

import torch
from torch.nn import functional as F

from draft.geometry import DETAIL_LENGTH

TEXT_X_TO_V_EPS = 0.05


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask
    while expanded.ndim < value.ndim:
        expanded = expanded.unsqueeze(-1)
    return (value * expanded).sum() / (expanded.sum() * value.shape[-1]).clamp_min(1)


def text_noisy(
    clean: torch.Tensor, time: torch.Tensor, noise_scale: float = 1.0, generator=None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    noise = (
        torch.randn(
            clean.shape, device=clean.device, dtype=clean.dtype, generator=generator
        )
        * noise_scale
    )
    shape = time.view((-1,) + (1,) * (clean.ndim - 1))
    return shape * clean + (1 - shape) * noise, clean, noise


def text_velocity_from_x(
    prediction: torch.Tensor,
    noisy: torch.Tensor,
    time: torch.Tensor,
    eps: float = TEXT_X_TO_V_EPS,
) -> torch.Tensor:
    shape = time.view((-1,) + (1,) * (noisy.ndim - 1))
    return (prediction - noisy) / (1 - shape).clamp_min(eps)


def elf_decoder_noisy(
    clean: torch.Tensor, p_mean: float, p_std: float, noise_scale: float, generator=None
) -> tuple[torch.Tensor, torch.Tensor]:
    if clean.ndim != 3 or clean.shape[1:] != (DETAIL_LENGTH, 1024):
        raise ValueError(
            f"ELF decoder requires [B,{DETAIL_LENGTH},1024] clean detail latents"
        )
    lambdas = torch.sigmoid(
        p_mean
        + p_std
        * torch.randn(
            clean.shape[0],
            clean.shape[1],
            1,
            device=clean.device,
            dtype=torch.float32,
            generator=generator,
        )
    ).to(clean.dtype)
    noise = (
        torch.randn(
            clean.shape, device=clean.device, dtype=clean.dtype, generator=generator
        )
        * noise_scale
    )
    return lambdas * clean + (1 - lambdas) * noise, lambdas


def image_noisy(
    clean: torch.Tensor, time: torch.Tensor, generator=None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    noise = (
        torch.randn(
            clean.shape, device=clean.device, dtype=clean.dtype, generator=generator
        )
        * 2
    )
    shape = time[:, None, None, None]
    return shape * clean + (1 - shape) * noise, clean - noise, noise


def clean_from_velocity(
    noisy: torch.Tensor, velocity: torch.Tensor, time: torch.Tensor
) -> torch.Tensor:
    shape = time.view((-1,) + (1,) * (noisy.ndim - 1))
    return noisy + (1 - shape) * velocity


def image_velocity_from_x(
    prediction: torch.Tensor,
    noisy: torch.Tensor,
    time: torch.Tensor,
    a_min: float = 0.05,
) -> torch.Tensor:
    return (prediction - noisy) / (1 - time[:, None, None, None]).clamp_min(a_min)


def text_flow_loss(
    prediction_x: torch.Tensor,
    noisy: torch.Tensor,
    clean: torch.Tensor,
    time: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    prediction_v = text_velocity_from_x(prediction_x, noisy, time)
    target_v = text_velocity_from_x(clean, noisy, time)
    return masked_mean((prediction_v.float() - target_v.float()).square(), mask)


def decoder_loss(
    logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    losses = F.cross_entropy(
        logits.float().flatten(0, 1), ids.flatten(), reduction="none"
    ).view_as(ids)
    return (losses * mask).sum() / mask.sum().clamp_min(1)


def image_flow_loss(
    prediction_x: torch.Tensor,
    noisy: torch.Tensor,
    clean: torch.Tensor,
    noise: torch.Tensor,
    time: torch.Tensor,
) -> torch.Tensor:
    return (
        (
            image_velocity_from_x(prediction_x, noisy, time).float()
            - (clean - noise).float()
        )
        .square()
        .mean()
    )


def preservation_loss(
    student_x: torch.Tensor,
    teacher_x: torch.Tensor,
    noisy: torch.Tensor,
    time: torch.Tensor,
) -> torch.Tensor:
    student = image_velocity_from_x(student_x, noisy, time)
    teacher = image_velocity_from_x(teacher_x, noisy, time)
    return (student.float() - teacher.float()).square().mean()
