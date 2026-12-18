from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            x
            * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps).to(
                x.dtype
            )
            * self.weight
        )


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        hidden = math.ceil(hidden / 8) * 8
        self.w1, self.w3, self.w2 = (
            nn.Linear(dim, hidden, bias=False),
            nn.Linear(dim, hidden, bias=False),
            nn.Linear(hidden, dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)
    return torch.cat((-b, a), -1)


def rope_1d(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    if positions.ndim == 1:
        positions = positions[None].expand(x.shape[0], -1)
    if tuple(positions.shape) != tuple(x.shape[:2]):
        raise ValueError("RoPE positions must match batch and sequence")
    dim = x.shape[-1]
    inv = 1.0 / (
        10000 ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim)
    )
    angles = positions.float()[..., None] * inv
    angles = torch.cat((angles, angles), -1)
    return (
        x * angles.cos().to(x.dtype)[..., None, :]
        + rotate_half(x) * angles.sin().to(x.dtype)[..., None, :]
    )


def rope_text(
    x: torch.Tensor, positions: torch.Tensor, control_tokens: int
) -> torch.Tensor:
    rotated = rope_1d(x, positions)
    if control_tokens:
        rotated[:, :control_tokens] = x[:, :control_tokens]
    return rotated


def rope_image(x: torch.Tensor, grid: int) -> torch.Tensor:
    if x.shape[1] == 0:
        return x
    if x.shape[1] != grid * grid:
        raise ValueError("image token count violates 2D RoPE grid")
    dim, axis_dim = x.shape[-1], x.shape[-1] // 2
    frequency = 1.0 / (
        10000
        ** (
            torch.arange(0, axis_dim, 2, device=x.device, dtype=torch.float32)
            / axis_dim
        )
    )
    axis = torch.arange(grid, device=x.device, dtype=torch.float32)
    base = torch.einsum("n,f->nf", axis, frequency)
    vertical, horizontal = torch.broadcast_tensors(base[:, None], base[None])
    angles = torch.cat((vertical, horizontal), -1)
    angles = torch.cat((angles, angles), -1).reshape(grid * grid, dim)
    return (
        x * angles.cos().to(x.dtype)[None, :, None]
        + rotate_half(x) * angles.sin().to(x.dtype)[None, :, None]
    )


def attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    attn_mask = None if mask is None else mask[:, None, None, :]
    value = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask
    )
    return value.transpose(1, 2)


class TextPreambleBlock(nn.Module):
    def __init__(
        self,
        dim: int = 1536,
        heads: int = 24,
        head_dim: int = 64,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.qkv, self.attn_proj = (
            nn.Linear(dim, 3 * heads * head_dim),
            nn.Linear(heads * head_dim, dim),
        )
        self.mlp, self.q_norm, self.k_norm = (
            SwiGLU(dim, int(dim * mlp_ratio)),
            RMSNorm(head_dim),
            RMSNorm(head_dim),
        )

    def forward(
        self,
        text: torch.Tensor,
        mask: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        control_tokens: int = 0,
    ) -> torch.Tensor:
        batch, length, _ = text.shape
        if positions is None:
            positions = torch.arange(length, device=text.device)[None].expand(batch, -1)
        q, k, v = (
            self.qkv(self.norm1(text))
            .reshape(batch, length, 3, self.heads, self.head_dim)
            .unbind(2)
        )
        q, k = (
            rope_text(self.q_norm(q), positions, control_tokens),
            rope_text(self.k_norm(k), positions, control_tokens),
        )
        delta = self.attn_proj(attention(q, k, v, mask).reshape(batch, length, -1))
        if mask is not None:
            delta = delta * mask[..., None]
        text = text + delta
        delta = self.mlp(self.norm2(text))
        return text + (delta if mask is None else delta * mask[..., None])


class JointBlock(nn.Module):
    def __init__(
        self,
        dim: int = 1536,
        heads: int = 24,
        head_dim: int = 64,
        mlp_ratio: float = 4.0,
        image_grid: int = 16,
    ):
        super().__init__()
        self.heads, self.head_dim, self.image_grid = heads, head_dim, image_grid
        self.img_norm1, self.img_norm2, self.txt_norm1, self.txt_norm2 = (
            RMSNorm(dim),
            RMSNorm(dim),
            RMSNorm(dim),
            RMSNorm(dim),
        )
        self.img_qkv, self.txt_qkv = nn.Linear(dim, 3 * dim), nn.Linear(dim, 3 * dim)
        self.img_q_norm, self.img_k_norm, self.txt_q_norm, self.txt_k_norm = (
            RMSNorm(head_dim),
            RMSNorm(head_dim),
            RMSNorm(head_dim),
            RMSNorm(head_dim),
        )
        self.img_attn_proj, self.txt_attn_proj = (
            nn.Linear(dim, dim),
            nn.Linear(dim, dim),
        )
        self.img_mlp, self.txt_mlp = (
            SwiGLU(dim, int(dim * mlp_ratio)),
            SwiGLU(dim, int(dim * mlp_ratio)),
        )

    def forward(
        self,
        image: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        text_positions: torch.Tensor | None = None,
        control_tokens: int = 0,
        visual_adapter_id: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if visual_adapter_id is not None and (
            visual_adapter_id not in ("V4", "V8")
            or not hasattr(self, "visual_adapters")
        ):
            raise ValueError("visual adapter is unavailable in this JointBlock")
        adapters = self.visual_adapters if visual_adapter_id is not None else None

        def linear(layer: nn.Linear, key: str, value: torch.Tensor) -> torch.Tensor:
            result = layer(value)
            if adapters is not None:
                result = result + adapters[key][visual_adapter_id](value)
            return result

        batch, text_length, _ = text.shape
        if text_positions is None:
            text_positions = torch.arange(text_length, device=text.device)[None].expand(
                batch, -1
            )
        image_length = image.shape[1]
        tq, tk, tv = (
            linear(self.txt_qkv, "txt_qkv", self.txt_norm1(text))
            .reshape(batch, text_length, 3, self.heads, self.head_dim)
            .unbind(2)
        )
        tq, tk = (
            rope_text(self.txt_q_norm(tq), text_positions, control_tokens),
            rope_text(self.txt_k_norm(tk), text_positions, control_tokens),
        )
        if image_length:
            iq, ik, iv = (
                self.img_qkv(self.img_norm1(image))
                .reshape(batch, image_length, 3, self.heads, self.head_dim)
                .unbind(2)
            )
            iq, ik = (
                rope_image(self.img_q_norm(iq), self.image_grid),
                rope_image(self.img_k_norm(ik), self.image_grid),
            )
            q, k, v = (
                torch.cat((tq, iq), 1),
                torch.cat((tk, ik), 1),
                torch.cat((tv, iv), 1),
            )
            full_mask = (
                None
                if text_mask is None
                else torch.cat(
                    (
                        text_mask,
                        torch.ones(
                            batch, image_length, dtype=torch.bool, device=text.device
                        ),
                    ),
                    1,
                )
            )
        else:
            q, k, v, full_mask = tq, tk, tv, text_mask
        out = attention(q, k, v, full_mask).reshape(
            batch, text_length + image_length, -1
        )
        text_delta = linear(self.txt_attn_proj, "txt_attn_proj", out[:, :text_length])
        if text_mask is not None:
            text_delta = text_delta * text_mask[..., None]
        text = text + text_delta
        if adapters is None:
            text_mlp = self.txt_mlp(self.txt_norm2(text))
        else:
            value = self.txt_norm2(text)
            text_mlp = linear(
                self.txt_mlp.w2,
                "txt_mlp_w2",
                F.silu(linear(self.txt_mlp.w1, "txt_mlp_w1", value))
                * linear(self.txt_mlp.w3, "txt_mlp_w3", value),
            )
        text = text + text_mlp * (1 if text_mask is None else text_mask[..., None])
        if image_length:
            image = image + self.img_attn_proj(out[:, text_length:])
            image = image + self.img_mlp(self.img_norm2(image))
        return image, text
