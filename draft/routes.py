from __future__ import annotations

import math

import torch

from draft.contracts import ControlTuple, DataRoute, ModelMode, TextObjective
from draft.data import EOS_TOKEN_ID, NORMALIZED_T5, PROMPT_LENGTH, PackedTextCondition
from draft.inference import sample_detail
from draft.metrics import decoder_metrics, flow_metrics, merge_metrics
from draft.objectives import elf_decoder_noisy, image_noisy, text_velocity_from_x


def _condition_with_target(
    condition: PackedTextCondition, target: torch.Tensor
) -> PackedTextCondition:
    return PackedTextCondition(
        torch.cat((condition.latents[:, :PROMPT_LENGTH], target), 1),
        condition.attention_mask,
        condition.position_ids,
        condition.prediction_mask,
        condition.token_ids,
        NORMALIZED_T5,
    )


def text_flow_time(
    batch: int, device: torch.device, generator: torch.Generator
) -> torch.Tensor:
    return torch.sigmoid(
        -1.5 + 0.8 * torch.randn(batch, device=device, generator=generator)
    )


def image_flow_time(
    batch: int, device: torch.device, generator: torch.Generator
) -> torch.Tensor:
    return torch.sigmoid(
        -0.8 + 0.8 * torch.randn(batch, device=device, generator=generator)
    )


def text_flow_inputs(
    clean: torch.Tensor, time_value: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    noise = torch.randn(
        clean.shape, dtype=clean.dtype, device=clean.device, generator=generator
    )
    return time_value[:, None, None] * clean + (
        1 - time_value[:, None, None]
    ) * noise, clean - noise


def self_condition_mask(
    batch: int, device: torch.device, generator: torch.Generator, probability: float
) -> torch.Tensor:
    return torch.rand(batch, device=device, generator=generator) < probability


def sample_cfg_scale(
    batch: int,
    device: torch.device,
    generator: torch.Generator,
    scale_min: float,
    scale_max: float,
) -> torch.Tensor:
    log_min = math.log(scale_min)
    log_max = math.log(scale_max)
    return 1.0 + torch.exp(
        torch.empty(batch, device=device).uniform_(
            log_min, log_max, generator=generator
        )
    )


def drop_text_condition(
    condition: PackedTextCondition, probability: float, generator: torch.Generator
) -> PackedTextCondition:
    dropped = (
        torch.rand(
            condition.latents.shape[0],
            device=condition.latents.device,
            generator=generator,
        )
        < probability
    )
    if not dropped.any():
        return condition
    latents = condition.latents.clone()
    attention = condition.attention_mask.clone()
    latents[dropped, :PROMPT_LENGTH] = 0
    attention[dropped, :PROMPT_LENGTH] = False
    return PackedTextCondition(
        latents,
        attention,
        condition.position_ids,
        condition.prediction_mask,
        condition.token_ids,
        condition.latent_space,
    )


def drop_image_condition(
    condition: PackedTextCondition, probability: float, generator: torch.Generator
) -> PackedTextCondition:
    dropped = (
        torch.rand(
            condition.latents.shape[0],
            device=condition.latents.device,
            generator=generator,
        )
        < probability
    )
    if not dropped.any():
        return condition
    latents = condition.latents.clone()
    attention = condition.attention_mask.clone()
    latents[dropped] = 0
    attention[dropped] = False
    return PackedTextCondition(
        latents,
        attention,
        condition.position_ids,
        condition.prediction_mask,
        condition.token_ids,
        condition.latent_space,
    )


def strict_elf_sc_cfg_forward(
    model,
    condition: PackedTextCondition,
    noisy: torch.Tensor,
    time_value: torch.Tensor,
    enabled: torch.Tensor,
    sampled_scale: torch.Tensor,
    text_endpoint_eps: float,
):
    """Run ELF's four full-batch passes; only the main pass records gradients."""
    zeros = torch.zeros_like(noisy)
    mask = enabled[:, None, None].to(noisy.dtype)
    with torch.no_grad():
        x_init = model(
            ModelMode.TEXT_FLOW,
            condition,
            text_time=time_value,
            self_cond_cfg_scale=sampled_scale,
            self_condition=zeros,
        ).text_prediction
    main = model(
        ModelMode.TEXT_FLOW,
        condition,
        text_time=time_value,
        self_cond_cfg_scale=sampled_scale,
        self_condition=mask * x_init,
    )
    with torch.no_grad():
        x_uncond = model(
            ModelMode.TEXT_FLOW,
            condition,
            text_time=time_value,
            self_cond_cfg_scale=sampled_scale,
            self_condition=zeros,
        ).text_prediction
        x_cond = model(
            ModelMode.TEXT_FLOW,
            condition,
            text_time=time_value,
            self_cond_cfg_scale=sampled_scale,
            self_condition=x_uncond,
        ).text_prediction
        v_uncond = text_velocity_from_x(x_uncond, noisy, time_value, text_endpoint_eps)
        v_cond = text_velocity_from_x(x_cond, noisy, time_value, text_endpoint_eps)
    return main, v_uncond, v_cond


def elf_guided_velocity_target(
    base_target: torch.Tensor,
    v_cond: torch.Tensor,
    v_uncond: torch.Tensor,
    enabled: torch.Tensor,
    sampled_scale: torch.Tensor,
) -> torch.Tensor:
    coefficient = (1.0 - sampled_scale.reciprocal())[:, None, None]
    return (
        base_target
        + enabled[:, None, None].to(base_target.dtype)
        * coefficient
        * (v_cond - v_uncond)
    ).detach()


def eos_canvas(
    token_ids: torch.Tensor, detail_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create ELF targets where mask is content-only and every remaining slot is EOS."""
    lengths = detail_mask.long().sum(-1)
    positions = torch.arange(token_ids.shape[1], device=token_ids.device)[None]
    if (lengths < 1).any() or not torch.equal(
        detail_mask, positions < lengths[:, None]
    ):
        raise ValueError("text content mask must be non-empty and contiguous")
    targets = torch.where(detail_mask, token_ids, EOS_TOKEN_ID)
    has_tail = lengths < token_ids.shape[1]
    if (
        has_tail.any()
        and not targets[has_tail]
        .masked_select(~detail_mask[has_tail])
        .eq(EOS_TOKEN_ID)
        .all()
    ):
        raise ValueError("non-empty text target tail must be EOS-filled")
    all_slots = torch.ones_like(detail_mask)
    eos_tail = positions == lengths[:, None]
    eos_tail &= lengths[:, None] < token_ids.shape[1]
    post_eos = positions > lengths[:, None]
    return targets, all_slots, eos_tail, post_eos


def eos_padded_targets(
    token_ids: torch.Tensor, detail_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    targets, all_slots, _, _ = eos_canvas(token_ids, detail_mask)
    return targets, all_slots


def route_key(control: ControlTuple) -> str:
    return f"{control.route.name.lower()}/{control.objective.name.lower()}"


def compute_loss(
    model,
    control: ControlTuple,
    batch,
    generator: torch.Generator,
    decoder: dict[str, float],
    self_conditioning: dict[str, float],
    sc_cfg: dict,
    cfg: dict[str, float],
    flow: dict[str, float],
    sampling: dict,
    rollout_text_sampling: dict,
):
    condition = batch.condition
    metrics: dict[str, list[torch.Tensor]] = {}
    prefix = route_key(control)
    if condition.latent_space != NORMALIZED_T5:
        raise ValueError("all routes require normalized T5")
    if control.route == DataRoute.TEXT_DETAIL:
        if condition.token_ids is None:
            raise ValueError("TEXT_DETAIL requires token IDs")
        clean = condition.latents[:, PROMPT_LENGTH:]
        detail_mask = condition.prediction_mask[:, PROMPT_LENGTH:]
        token_ids = condition.token_ids[:, PROMPT_LENGTH:]
        decoder_targets, canvas_mask, eos_tail_mask, post_eos_mask = eos_canvas(
            token_ids, detail_mask
        )
        if control.objective == TextObjective.FLOW:
            condition = drop_text_condition(
                condition, cfg["text_condition_drop_prob"], generator
            )
            time_value = text_flow_time(clean.shape[0], clean.device, generator)
            noisy, _ = text_flow_inputs(clean, time_value, generator)
            noisy_condition = _condition_with_target(condition, noisy)
            enabled = self_condition_mask(
                clean.shape[0],
                clean.device,
                generator,
                self_conditioning["probability"],
            )
            sampled_scale = sample_cfg_scale(
                clean.shape[0],
                clean.device,
                generator,
                sc_cfg["scale_min"],
                sc_cfg["scale_max"],
            )
            output, v_uncond, v_cond = strict_elf_sc_cfg_forward(
                model,
                noisy_condition,
                noisy,
                time_value,
                enabled,
                sampled_scale,
                flow["text_endpoint_eps"],
            )
            prediction = text_velocity_from_x(
                output.text_prediction, noisy, time_value, flow["text_endpoint_eps"]
            )
            base_target = text_velocity_from_x(
                clean, noisy, time_value, flow["text_endpoint_eps"]
            )
            target = elf_guided_velocity_target(
                base_target, v_cond, v_uncond, enabled, sampled_scale
            )
            merge_metrics(
                metrics,
                flow_metrics(
                    f"train/{prefix}/flow", prediction, target, canvas_mask, time_value
                ),
            )
            merge_metrics(
                metrics,
                flow_metrics(
                    f"train/{prefix}/flow_content",
                    prediction,
                    target,
                    detail_mask,
                    time_value,
                ),
            )
            merge_metrics(
                metrics,
                flow_metrics(
                    f"train/{prefix}/flow_eos_tail",
                    prediction,
                    target,
                    eos_tail_mask,
                    time_value,
                ),
            )
            merge_metrics(
                metrics,
                flow_metrics(
                    f"train/{prefix}/flow_post_eos",
                    prediction,
                    target,
                    post_eos_mask,
                    time_value,
                ),
            )
            loss = metrics[f"train/{prefix}/flow/mse"][0] / metrics[
                f"train/{prefix}/flow/mse"
            ][1].clamp_min(1)
            return loss, metrics
        if control.objective != TextObjective.DECODE:
            raise ValueError("TEXT_DETAIL requires flow or decode")
        inputs, _ = elf_decoder_noisy(
            clean,
            decoder["p_mean"],
            decoder["p_std"],
            decoder["noise_scale"],
            generator,
        )
        output = model(
            ModelMode.TEXT_DECODE,
            _condition_with_target(condition, inputs),
            text_time=torch.ones(clean.shape[0], device=clean.device),
            self_cond_cfg_scale=torch.zeros(clean.shape[0], device=clean.device),
        )
        merge_metrics(
            metrics,
            decoder_metrics(
                f"train/{prefix}",
                output.decoder_logits,
                decoder_targets,
                canvas_mask,
                EOS_TOKEN_ID,
            ),
        )
        merge_metrics(
            metrics,
            decoder_metrics(
                f"train/{prefix}/content",
                output.decoder_logits,
                decoder_targets,
                detail_mask,
                EOS_TOKEN_ID,
                include_eos=False,
                include_logit_stats=True,
            ),
        )
        merge_metrics(
            metrics,
            decoder_metrics(
                f"train/{prefix}/eos_tail",
                output.decoder_logits,
                decoder_targets,
                eos_tail_mask,
                EOS_TOKEN_ID,
            ),
        )
        merge_metrics(
            metrics,
            decoder_metrics(
                f"train/{prefix}/post_eos",
                output.decoder_logits,
                decoder_targets,
                post_eos_mask,
                EOS_TOKEN_ID,
            ),
        )
        loss = metrics[f"train/{prefix}/ce"][0] / metrics[f"train/{prefix}/ce"][
            1
        ].clamp_min(1)
        return loss, metrics
    if (
        control.route
        not in {
            DataRoute.IMAGE_CAPTION,
            DataRoute.IMAGE_PROMPT_DETAIL,
            DataRoute.IMAGE_PROMPT_ROLLOUT,
        }
        or batch.images is None
    ):
        raise ValueError("image route requires cached images")
    if control.route == DataRoute.IMAGE_PROMPT_ROLLOUT:
        prompt = condition.latents[:, :PROMPT_LENGTH]
        prompt_mask = condition.attention_mask[:, :PROMPT_LENGTH]
        with torch.no_grad():
            generated_detail = sample_detail(
                model,
                prompt,
                prompt_mask,
                rollout_text_sampling["steps"],
                generator,
                cfg["text_condition_cfg_scale"],
                sc_cfg["sampling_scale"],
                flow["text_endpoint_eps"],
                rollout_text_sampling["solver"],
            )
        generated_detail = generated_detail.detach()
        if generated_detail.requires_grad or generated_detail.grad_fn is not None:
            raise RuntimeError("rollout detail must be detached")
        condition = _condition_with_target(condition, generated_detail)
    condition = drop_image_condition(
        condition, cfg["image_condition_drop_prob"], generator
    )
    time_value = image_flow_time(batch.images.shape[0], batch.images.device, generator)
    noisy, _, noise = image_noisy(batch.images, time_value, generator)
    output = model(ModelMode.IMAGE_FLOW, condition, image=noisy)
    target = batch.images - noise
    prediction = (output.image_prediction - noisy) / (
        1 - time_value[:, None, None, None]
    ).clamp_min(flow["image_a_min"])
    mask = torch.ones(prediction.shape[:1], device=prediction.device, dtype=torch.bool)
    merge_metrics(
        metrics,
        flow_metrics(f"train/{prefix}/flow", prediction, target, mask, time_value),
    )
    loss = metrics[f"train/{prefix}/flow/mse"][0] / metrics[f"train/{prefix}/flow/mse"][
        1
    ].clamp_min(1)
    return loss, metrics


def configure_freeze(
    model: torch.nn.Module, profile: str = "all"
) -> dict[str, list[torch.nn.Parameter]]:
    if profile != "all":
        raise ValueError("v1.4 trains every model parameter")
    decay = []
    no_decay = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(True)
        if (
            parameter.ndim < 2
            or name.endswith(".bias")
            or name in {"time_tokens", "sc_cfg_tokens", "mode_tokens"}
        ):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    if (
        not decay
        or not no_decay
        or len({id(parameter) for parameter in decay + no_decay})
        != len(list(model.parameters()))
    ):
        raise RuntimeError("optimizer parameter grouping is incomplete")
    return {"decay": decay, "no_decay": no_decay}
