"""Shared FLAN-T5 space, continuous sampling and optional parallel read-out."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from draft.contracts import ModelMode
from draft.inference import _condition, sample_detail, sample_image
from draft.model import DRAFT, DraftModelConfig
from draft.normalization import TextNormalization
from draft.terms import apply_edit, retention


class Encoder:
    def __init__(self, name, device):
        from transformers import AutoTokenizer, T5EncoderModel

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        assert self.tokenizer.eos_token_id == 1
        self.net = (
            T5EncoderModel.from_pretrained(name)
            .eval()
            .requires_grad_(False)
            .to(self.device)
        )

    @torch.no_grad()
    def raw(self, texts, length):
        data = self.tokenizer(
            texts,
            padding="max_length",
            max_length=length,
            truncation=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        mask = data.attention_mask.bool().to(self.device)
        ids = data.input_ids.to(self.device).masked_fill(
            ~mask, self.tokenizer.eos_token_id
        )
        if not mask.any(1).all():
            raise ValueError("Empty text. Use the empty-slot ablation to mask D.")
        hidden = self.net(input_ids=ids, attention_mask=mask).last_hidden_state
        return hidden, mask, ids


class Pipeline:
    def __init__(self, folder, variant="draft", device="cuda", encoder=None):
        root = Path(folder)
        self.cfg = json.loads((root / "config.json").read_text())
        spec = self.cfg["variants"][variant]
        self.steps = spec["text_steps"]
        self.device = torch.device(device)
        self.norm = TextNormalization.from_file(
            root / self.cfg["normalization"], "channel"
        )
        with torch.device("meta"):
            model = DRAFT(DraftModelConfig(**self.cfg["model"]))
        model.load_state_dict(
            load_file(root / spec["weights"]), strict=True, assign=True
        )
        self.model = model.eval().requires_grad_(False).to(self.device)
        self.encoder = Encoder(encoder or self.cfg["encoder"], self.device)

    def encode(self, text, length):
        x, mask, _ = self.encoder.raw([text], length)
        return self.norm.normalize(x), mask

    def noise(self, seed):
        return torch.Generator(device=self.device).manual_seed(seed)

    def precision(self):
        return torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        )

    @torch.no_grad()
    def sample(self, prompt, seed=42, steps=None):
        with self.precision():
            p, mask = self.encode(prompt, 128)
            d = sample_detail(
                self.model,
                p,
                mask,
                self.steps if steps is None else steps,
                self.noise(seed),
                self.cfg["text_cfg"],
                self.cfg["w"],
            )
        return d

    @torch.no_grad()
    def readout(self, prompt, d):
        with self.precision():
            p, mask = self.encode(prompt, 128)
            logits = self.model(
                ModelMode.TEXT_DECODE,
                _condition(p, mask, d),
                text_time=p.new_ones(1),
                self_cond_cfg_scale=p.new_zeros(1),
            ).decoder_logits
        ids = logits[0].argmax(-1).tolist()
        eos = self.encoder.tokenizer.eos_token_id
        ended = eos in ids
        if ended:
            ids = ids[: ids.index(eos)]
        text = self.encoder.tokenizer.decode(ids, skip_special_tokens=False)
        audit = retention([prompt], [text])[0]
        missing = {
            k: [word for word, hit in pairs if not hit]
            for k, pairs in audit.items()
            if k != "content"
        }
        return dict(prediction=text, token_ids=ids, has_eos=ended, missing=missing)

    @torch.no_grad()
    def render(self, prompt, d, seed=43, mode="continuous"):
        with self.precision():
            p, mask = self.encode(prompt, 128)
            if mode == "reencode":
                d = self.readout(prompt, d)["prediction"]
            if isinstance(d, str):
                d = self.encode(d, 512)[0]
            if mode == "d-only":
                p, mask = torch.zeros_like(p), torch.zeros_like(mask)
            elif mode == "empty":
                d = p.new_zeros(1, 512, 1024)
            elif mode not in ("continuous", "reencode"):
                raise ValueError(mode)
            cond = _condition(p, mask, d)
            if mode == "empty":
                cond.attention_mask[:, 128:] = False
            rgb = sample_image(
                self.model,
                cond,
                self.cfg["image_steps"],
                self.noise(seed),
                self.cfg["image_cfg"],
            )[0]
        return Image.fromarray(
            rgb.float()
            .clamp(-1, 1)
            .add(1)
            .mul(127.5)
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--encoder")
    ap.add_argument("--variant", choices=["draft", "draft_r"], default="draft")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--text-seed", type=int, default=42)
    ap.add_argument("--image-seed", type=int, default=43)
    ap.add_argument("--output", type=Path, default=Path("sample.png"))
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--edit", nargs=2, metavar=("FROM", "TO"))
    group.add_argument("--detail")
    group.add_argument("--interpolate", type=int, metavar="SECOND_SEED")
    group.add_argument("--read-only", action="store_true")
    group.add_argument(
        "--mode",
        choices=["continuous", "reencode", "empty", "d-only"],
        default="continuous",
    )
    ap.add_argument("--require-terms", action="store_true")
    a = ap.parse_args()
    pipe = Pipeline(a.model, a.variant, a.device, a.encoder)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    d = a.detail
    if d is None and a.mode != "empty":
        d = pipe.sample(a.prompt, a.text_seed, a.steps)
        rec = pipe.readout(a.prompt, d)
        print(
            json.dumps(
                {k: v for k, v in rec.items() if k != "token_ids"}, ensure_ascii=False
            ),
            flush=True,
        )
        if a.read_only:
            return
        if a.require_terms and any(rec["missing"].values()):
            raise SystemExit("Missing prompt terms. Image sampling skipped.")
        if a.edit:
            d, count = apply_edit(rec["prediction"], {"replace": [a.edit]})
            if not count:
                raise SystemExit("No matching word in read-out.")
            print(d)
        if a.interpolate is not None:
            end = pipe.sample(a.prompt, a.interpolate, a.steps)
            for i, alpha in enumerate(np.linspace(0, 1, 5)):
                img = pipe.render(
                    a.prompt, torch.lerp(d, end, float(alpha)), a.image_seed
                )
                img.save(a.output.with_name(f"{a.output.stem}-{i}.png"))
            return
    pipe.render(a.prompt, d, a.image_seed, a.mode).save(a.output)


if __name__ == "__main__":
    main()
