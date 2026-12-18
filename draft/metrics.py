from __future__ import annotations

import math

import torch
import torch.distributed as dist

TIME_BUCKETS = 10


def add_metric(
    values: dict[str, list[torch.Tensor]],
    name: str,
    total: torch.Tensor | float,
    count: torch.Tensor | float,
) -> None:
    device = (
        total.device
        if torch.is_tensor(total)
        else (count.device if torch.is_tensor(count) else None)
    )
    total = torch.as_tensor(total, device=device, dtype=torch.float64)
    count = torch.as_tensor(count, device=device, dtype=torch.float64)
    if name not in values:
        values[name] = [torch.zeros_like(total), torch.zeros_like(count)]
    values[name][0].add_(total)
    values[name][1].add_(count)


def add_max_metric(
    values: dict[str, list[torch.Tensor]], name: str, value: torch.Tensor | float
) -> None:
    value = torch.as_tensor(
        value,
        device=value.device if torch.is_tensor(value) else None,
        dtype=torch.float64,
    )
    if name not in values:
        values[name] = [value.clone(), torch.ones_like(value)]
    else:
        values[name][0].copy_(torch.maximum(values[name][0], value))


def _is_max_metric(name: str) -> bool:
    return name.endswith("/logit_abs_max") or name.endswith("/rank_max")


def merge_metrics(
    target: dict[str, list[torch.Tensor]], source: dict[str, list[torch.Tensor]]
) -> None:
    for name, (total, count) in source.items():
        if _is_max_metric(name):
            add_max_metric(target, name, total)
        else:
            add_metric(target, name, total, count)


def reduce_metrics(values: dict[str, list[torch.Tensor]]) -> dict[str, float | None]:
    names = sorted(values)
    if dist.is_available() and dist.is_initialized():
        gathered_names: list[list[str] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_names, names)
        names = sorted(
            {name for rank_names in gathered_names for name in rank_names or ()}
        )
    if not names:
        return {}
    device = (
        next(iter(values.values()))[0].device
        if values
        else torch.device("cuda", torch.cuda.current_device())
    )
    packed = torch.stack(
        [
            torch.stack(values[name])
            if name in values
            else torch.zeros(2, device=device, dtype=torch.float64)
            for name in names
        ]
    )
    if dist.is_available() and dist.is_initialized():
        sum_indices = torch.tensor(
            [index for index, name in enumerate(names) if not _is_max_metric(name)],
            device=packed.device,
        )
        max_indices = torch.tensor(
            [index for index, name in enumerate(names) if _is_max_metric(name)],
            device=packed.device,
        )
        if sum_indices.numel():
            summed = packed.index_select(0, sum_indices)
            dist.all_reduce(summed, op=dist.ReduceOp.SUM)
            packed.index_copy_(0, sum_indices, summed)
        if max_indices.numel():
            maxima = packed.index_select(0, max_indices)
            maximum_values = maxima[:, 0].contiguous()
            dist.all_reduce(maximum_values, op=dist.ReduceOp.MAX)
            maxima[:, 0].copy_(maximum_values)
            packed.index_copy_(0, max_indices, maxima)
    result = {}
    for index, name in enumerate(names):
        total, count = packed[index]
        if count.item() == 0 and (
            name.endswith("/eos_generation_rate")
            or name.endswith("/first_eos_position_accuracy")
            or name.endswith("/first_eos_position")
        ):
            result[name] = None
        else:
            result[name] = float((total / count.clamp_min(1)).item())
        if name.endswith("/logit_rms") and result[name] is not None:
            result[name] = math.sqrt(max(result[name], 0.0))
        result[f"{name}_sum"] = float(total.item())
        result[f"{name}_count"] = float(count.item())
    return result


def time_bucket(time_value: torch.Tensor) -> torch.Tensor:
    return (time_value.float().mul(TIME_BUCKETS).long()).clamp_(0, TIME_BUCKETS - 1)


def flow_metrics(
    prefix: str,
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    time_value: torch.Tensor,
) -> dict[str, list[torch.Tensor]]:
    values: dict[str, list[torch.Tensor]] = {}
    expanded = mask
    while expanded.ndim < prediction.ndim:
        expanded = expanded.unsqueeze(-1)
    valid = expanded.expand_as(prediction)
    error = (prediction.float() - target.float()).square()
    add_metric(values, f"{prefix}/mse", error.masked_select(valid).sum(), valid.sum())
    masked_prediction = prediction.float() * valid
    masked_target = target.float() * valid
    flat_prediction = masked_prediction.reshape(prediction.shape[0], -1)
    flat_target = masked_target.reshape(target.shape[0], -1)
    sample_mask = mask.reshape(mask.shape[0], -1).any(-1)
    cosine = torch.nn.functional.cosine_similarity(flat_prediction, flat_target, dim=-1)
    pred_std = flat_prediction.std(dim=-1, unbiased=False)
    target_std = flat_target.std(dim=-1, unbiased=False)
    add_metric(
        values,
        f"{prefix}/velocity_pred_std",
        pred_std[sample_mask].sum(),
        sample_mask.sum(),
    )
    add_metric(
        values,
        f"{prefix}/velocity_target_std",
        target_std[sample_mask].sum(),
        sample_mask.sum(),
    )
    add_metric(
        values,
        f"{prefix}/velocity_cosine",
        cosine[sample_mask].sum(),
        sample_mask.sum(),
    )
    buckets = time_bucket(time_value)
    for bucket in range(TIME_BUCKETS):
        chosen = buckets == bucket
        chosen_valid = valid[chosen]
        if chosen_valid.numel():
            add_metric(
                values,
                f"{prefix}/mse_t{bucket:02d}",
                error[chosen].masked_select(chosen_valid).sum(),
                chosen_valid.sum(),
            )
    return values


def decoder_metrics(
    prefix: str,
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    mask: torch.Tensor,
    eos_token_id: int = 1,
    include_eos: bool = True,
    include_logit_stats: bool = False,
) -> dict[str, list[torch.Tensor]]:
    values: dict[str, list[torch.Tensor]] = {}
    losses = torch.nn.functional.cross_entropy(
        logits.float().flatten(0, 1), token_ids.flatten(), reduction="none"
    ).view_as(token_ids)
    count = mask.sum()
    add_metric(values, f"{prefix}/ce", (losses * mask).sum(), count)
    predicted = logits.argmax(-1)
    correct = ((predicted == token_ids) & mask).sum()
    add_metric(values, f"{prefix}/token_accuracy", correct, count)
    if include_logit_stats:
        logit_square_sum = torch.zeros((), device=logits.device, dtype=torch.float64)
        logit_abs_max = torch.zeros((), device=logits.device, dtype=torch.float32)
        expanded_mask = mask[..., None]
        for start in range(0, logits.shape[-1], 1024):
            chunk = logits[..., start : start + 1024].detach().float()
            valid_chunk = expanded_mask.expand_as(chunk)
            selected = chunk.masked_select(valid_chunk)
            logit_square_sum.add_(selected.square().sum(dtype=torch.float64))
            if selected.numel():
                logit_abs_max.copy_(torch.maximum(logit_abs_max, selected.abs().amax()))
        add_metric(
            values, f"{prefix}/logit_rms", logit_square_sum, count * logits.shape[-1]
        )
        add_max_metric(values, f"{prefix}/logit_abs_max", logit_abs_max)
    if include_eos:
        predicted_eos = (predicted == eos_token_id) & mask
        target_eos = (token_ids == eos_token_id) & mask
        has_eos = predicted_eos.any(-1)
        first_predicted = torch.where(
            predicted_eos,
            torch.arange(predicted.shape[1], device=predicted.device),
            predicted.shape[1],
        ).amin(-1)
        first_target = torch.where(
            target_eos,
            torch.arange(token_ids.shape[1], device=token_ids.device),
            token_ids.shape[1],
        ).amin(-1)
        target_has_eos = target_eos.any(-1)
        add_metric(
            values,
            f"{prefix}/target_has_eos",
            target_has_eos.sum(),
            target_has_eos.numel(),
        )
        add_metric(
            values,
            f"{prefix}/eos_generation_rate",
            has_eos[target_has_eos].sum(),
            target_has_eos.sum(),
        )
        add_metric(
            values,
            f"{prefix}/first_eos_position_accuracy",
            ((first_predicted == first_target) & target_has_eos).sum(),
            target_has_eos.sum(),
        )
        add_metric(
            values,
            f"{prefix}/first_eos_position",
            first_predicted[has_eos].sum(),
            has_eos.sum(),
        )
        add_metric(
            values,
            f"{prefix}/eos_count_per_sequence",
            predicted_eos.sum(),
            predicted.shape[0],
        )
    return values
