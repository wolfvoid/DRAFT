from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from draft.attention import JointBlock, RMSNorm, TextPreambleBlock
from draft.contracts import ModelMode
from draft.data import NORMALIZED_T5, PROMPT_LENGTH, TEXT_LENGTH, PackedTextCondition
from draft.geometry import DETAIL_LENGTH


@dataclass(frozen=True)
class DraftModelConfig:
    image_resolution: int = 512
    patch_size: int = 16
    in_channels: int = 3
    pca_channels: int = 128
    text_latent_dim: int = 1024
    hidden_size: int = 1280
    layers: int = 22
    text_preamble_layers: int = 2
    heads: int = 20
    head_dim: int = 64
    mlp_ratio: float = 2.7
    max_text_length: int = TEXT_LENGTH
    control_group_size: int = 4
    fourier_dim: int = 256
    vocab_size: int = 32128
    decoder_final_norm: bool = False

    def __post_init__(self):
        fixed = (512, 3, 128, 1024, 1280, 22, 2, 20, 64, TEXT_LENGTH, 4, False)
        actual = (
            self.image_resolution,
            self.in_channels,
            self.pca_channels,
            self.text_latent_dim,
            self.hidden_size,
            self.layers,
            self.text_preamble_layers,
            self.heads,
            self.head_dim,
            self.max_text_length,
            self.control_group_size,
            self.decoder_final_norm,
        )
        if (
            actual != fixed
            or self.patch_size not in {16, 32}
            or not math.isclose(self.mlp_ratio, 2.7)
        ):
            raise ValueError("Draft architecture is frozen")
        if (
            self.heads * self.head_dim != self.hidden_size
            or int(self.hidden_size * self.mlp_ratio) != 3456
        ):
            raise ValueError("Draft attention or SwiGLU geometry is invalid")


@dataclass
class DraftOutput:
    mode: ModelMode
    text_prediction: torch.Tensor | None = None
    decoder_logits: torch.Tensor | None = None
    image_prediction: torch.Tensor | None = None
    text_hidden: torch.Tensor | None = None
    image_hidden: torch.Tensor | None = None


class TimeEmbedding(nn.Module):
    def __init__(self, hidden: int, fourier: int = 256):
        super().__init__()
        self.fourier = fourier
        self.mlp = nn.Sequential(
            nn.Linear(fourier, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        half = self.fourier // 2
        frequency = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=value.device, dtype=torch.float32)
            / half
        )
        phase = value.float()[:, None] * frequency[None]
        return self.mlp(
            torch.cat((phase.cos(), phase.sin()), -1).to(self.mlp[0].weight.dtype)
        )


class BottleneckPatchEmbed(nn.Module):
    def __init__(self, config: DraftModelConfig):
        super().__init__()
        self.proj1 = nn.Conv2d(
            3, config.pca_channels, config.patch_size, config.patch_size, bias=False
        )
        self.proj2 = nn.Linear(config.pca_channels, config.hidden_size)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.proj2(self.proj1(image).flatten(2).transpose(1, 2))


def position_2d(
    dim: int, grid: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    axis = torch.arange(grid, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    omega = 1.0 / (
        10000
        ** (torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4))
    )
    x, y = xx.flatten()[:, None] * omega, yy.flatten()[:, None] * omega
    return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), -1).to(dtype)[None]


class TextPredictionHead(nn.Module):
    def __init__(self, hidden: int, output: int):
        super().__init__()
        self.norm, self.linear = RMSNorm(hidden), nn.Linear(hidden, output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm(x))


class TextDecoderHead(nn.Module):
    def __init__(self, hidden: int, latent: int, vocab: int):
        super().__init__()
        self.proj = nn.Linear(hidden, latent)
        self.vocab = nn.Linear(latent, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vocab(torch.nn.functional.gelu(self.proj(x)))


class ImageHead(nn.Module):
    def __init__(self, config: DraftModelConfig):
        super().__init__()
        self.norm_final, self.linear = (
            RMSNorm(config.hidden_size),
            nn.Linear(config.hidden_size, config.patch_size * config.patch_size * 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm_final(x))


class DRAFT(nn.Module):
    def __init__(self, config: DraftModelConfig = DraftModelConfig()):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        self.img_embedder = BottleneckPatchEmbed(config)
        self.txt_embedder = nn.Linear(config.text_latent_dim, hidden, bias=False)
        self.txt_preamble_blocks = nn.ModuleList(
            [
                TextPreambleBlock(
                    hidden, config.heads, config.head_dim, config.mlp_ratio
                )
                for _ in range(config.text_preamble_layers)
            ]
        )
        self.double_blocks = nn.ModuleList(
            [
                JointBlock(
                    hidden,
                    config.heads,
                    config.head_dim,
                    config.mlp_ratio,
                    config.image_resolution // config.patch_size,
                )
                for _ in range(config.layers)
            ]
        )
        self.final_layer = ImageHead(config)
        self.self_cond_proj = nn.Linear(
            config.text_latent_dim * 2, config.text_latent_dim
        )
        self.time_tokens = nn.Parameter(torch.empty(1, 4, hidden))
        self.sc_cfg_tokens = nn.Parameter(torch.empty(1, 4, hidden))
        self.mode_tokens = nn.Parameter(torch.empty(3, 4, hidden))
        self.text_time_embedder = TimeEmbedding(hidden, config.fourier_dim)
        self.self_cond_cfg_embedder = TimeEmbedding(hidden, config.fourier_dim)
        self.text_prediction_head = TextPredictionHead(hidden, config.text_latent_dim)
        self.text_decoder_head = TextDecoderHead(
            hidden, config.text_latent_dim, config.vocab_size
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for value in (self.time_tokens, self.sc_cfg_tokens, self.mode_tokens):
            nn.init.normal_(value, std=0.02)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def compile_joint_blocks(self) -> int:
        for block in self.double_blocks:
            block.compile(fullgraph=True, dynamic=False)
        return len(self.double_blocks)

    @property
    def control_tokens(self) -> int:
        return 3 * self.config.control_group_size

    def image_tokens(self, image: torch.Tensor) -> torch.Tensor:
        if image.shape[1:] != (3, 512, 512):
            raise ValueError("image contract requires NCHW RGB 512")
        value = self.img_embedder(image.to(self.img_embedder.proj1.weight.dtype))
        grid = self.config.image_resolution // self.config.patch_size
        return value + position_2d(
            self.config.hidden_size, grid, value.device, value.dtype
        )

    def unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        patch = self.config.patch_size
        grid = self.config.image_resolution // patch
        if tokens.shape[1] != grid * grid:
            raise ValueError("image token count does not match patch geometry")
        return (
            tokens.reshape(tokens.shape[0], grid, grid, 3, patch, patch)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(
                tokens.shape[0],
                3,
                self.config.image_resolution,
                self.config.image_resolution,
            )
        )

    def _text(
        self,
        condition: PackedTextCondition,
        mode: ModelMode,
        text_time: torch.Tensor | None,
        self_cond_cfg_scale: torch.Tensor | None,
        self_condition: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if condition.latent_space != NORMALIZED_T5 or condition.latents.shape[1:] != (
            TEXT_LENGTH,
            self.config.text_latent_dim,
        ):
            raise ValueError(
                f"model requires normalized fixed [{PROMPT_LENGTH}+{DETAIL_LENGTH}] T5 condition"
            )
        if any(
            value.shape != condition.latents.shape[:2]
            for value in (
                condition.attention_mask,
                condition.position_ids,
                condition.prediction_mask,
            )
        ):
            raise ValueError("text metadata shape mismatch")
        latents = condition.latents
        if mode == ModelMode.TEXT_FLOW:
            target = latents[:, PROMPT_LENGTH:]
            if self_condition is None:
                self_condition = torch.zeros_like(target)
            if self_condition.shape != target.shape:
                raise ValueError(
                    f"self-conditioning must match [B,{DETAIL_LENGTH},1024] target"
                )
            target = self.self_cond_proj(
                torch.cat((target, self_condition.detach()), -1)
            )
            latents = torch.cat((latents[:, :PROMPT_LENGTH], target), 1)
        elif self_condition is not None:
            raise ValueError("self-conditioning is exclusive to TEXT_FLOW")
        hidden = self.txt_embedder(latents.to(self.txt_embedder.weight.dtype))
        batch = hidden.shape[0]
        if mode in {ModelMode.TEXT_FLOW, ModelMode.TEXT_DECODE}:
            if (
                text_time is None
                or self_cond_cfg_scale is None
                or text_time.shape != (batch,)
                or self_cond_cfg_scale.shape != (batch,)
            ):
                raise ValueError("text modes require batch-shaped time and SC scale")
            controls = torch.cat(
                (
                    self.time_tokens + self.text_time_embedder(text_time)[:, None],
                    self.sc_cfg_tokens
                    + self.self_cond_cfg_embedder(self_cond_cfg_scale)[:, None],
                    self.mode_tokens[int(mode)][None].expand(batch, -1, -1),
                ),
                1,
            )
        else:
            controls = torch.cat(
                (
                    hidden.new_zeros(batch, 8, self.config.hidden_size),
                    self.mode_tokens[int(mode)][None].expand(batch, -1, -1),
                ),
                1,
            )
        text = torch.cat((controls, hidden), 1)
        mask = torch.cat(
            (
                torch.ones(
                    batch, self.control_tokens, dtype=torch.bool, device=text.device
                ),
                condition.attention_mask.bool(),
            ),
            1,
        )
        positions = torch.cat(
            (
                torch.zeros(
                    batch, self.control_tokens, dtype=torch.long, device=text.device
                ),
                condition.position_ids.long(),
            ),
            1,
        )
        return text, mask, positions

    def forward(
        self,
        mode: ModelMode,
        condition: PackedTextCondition,
        image: torch.Tensor | None = None,
        text_time: torch.Tensor | None = None,
        self_cond_cfg_scale: torch.Tensor | None = None,
        self_condition: torch.Tensor | None = None,
        visual_adapter_id: str | None = None,
    ) -> DraftOutput:
        mode = ModelMode(mode)
        if visual_adapter_id is not None and (
            visual_adapter_id not in ("V4", "V8") or mode != ModelMode.TEXT_FLOW
        ):
            raise ValueError("visual adapter requires TEXT_FLOW and V4 or V8")
        if visual_adapter_id is not None and not hasattr(
            self.double_blocks[16], "visual_adapters"
        ):
            raise ValueError("visual adapters are not registered")
        if (mode == ModelMode.IMAGE_FLOW) != (image is not None):
            raise ValueError(
                "IMAGE_FLOW requires image and text modes require no image"
            )
        text, mask, positions = self._text(
            condition, mode, text_time, self_cond_cfg_scale, self_condition
        )
        image_hidden = (
            text.new_empty(text.shape[0], 0, self.config.hidden_size)
            if image is None
            else self.image_tokens(image)
        )
        for block in self.txt_preamble_blocks:
            text = block(text, mask, positions, self.control_tokens)
        for index, block in enumerate(self.double_blocks):
            if visual_adapter_id is not None and index >= 16:
                image_hidden, text = block(
                    image_hidden,
                    text,
                    mask,
                    positions,
                    self.control_tokens,
                    visual_adapter_id,
                )
            else:
                image_hidden, text = block(
                    image_hidden, text, mask, positions, self.control_tokens
                )
        output = DraftOutput(mode, text_hidden=text, image_hidden=image_hidden)
        detail_hidden = text[
            :, self.control_tokens + PROMPT_LENGTH : self.control_tokens + TEXT_LENGTH
        ]
        if mode == ModelMode.TEXT_FLOW:
            output.text_prediction = self.text_prediction_head(detail_hidden)
        elif mode == ModelMode.TEXT_DECODE:
            output.decoder_logits = self.text_decoder_head(detail_hidden)
        else:
            output.image_prediction = self.unpatchify(self.final_layer(image_hidden))
        return output
