"""Compact distributed reference trainer. Run from the repository root."""

import argparse
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from draft.contracts import ControlTuple, DataRoute, Modality, TextObjective
from draft.data import RouteBatch, fixed_text_condition
from draft.model import DRAFT, DraftModelConfig
from draft.normalization import TextNormalization
from draft.routes import compute_loss, configure_freeze


def read(path):
    return json.loads(Path(path).read_text())


def control(i, seed):
    route = [0, 0, 1, 2, 3][i]
    obj = [TextObjective.FLOW, TextObjective.DECODE][i] if i < 2 else TextObjective.NONE
    return ControlTuple(Modality(i >= 2), DataRoute(route), obj, seed)


class Cache:
    def __init__(self, root, mix, stats):
        self.root = root
        self.norm = TextNormalization.from_file(stats, "channel")
        self.sources = list(mix)
        self.files = {s: read(root / s / "index.json") for s in mix}
        self.weights = (
            list(mix.values())
            if isinstance(mix, dict)
            else [sum(n for _, n in self.files[s]) for s in mix]
        )
        self.cumulative = {}
        for source, files in self.files.items():
            import itertools

            self.cumulative[source] = list(itertools.accumulate(n for _, n in files))

    def batch(self, n, route, rng, device):
        # Select chunks by row count, then take shuffled rows within each chunk.
        chunks = []
        while n:
            source = rng.choices(self.sources, self.weights)[0]
            f, count = rng.choices(
                self.files[source], cum_weights=self.cumulative[source]
            )[0]
            data = torch.load(
                self.root / source / f, map_location="cpu", weights_only=True
            )
            take = min(n, count)
            ids = rng.sample(range(count), take)
            chunks.append({k: v[ids] for k, v in data.items() if k != "keys"})
            n -= take

        def cat(k):
            return torch.cat([x[k] for x in chunks]).to(device)

        p, d = [self.norm.normalize(cat(k).float()) for k in ("prompt", "detail")]
        mask = cat("prompt_mask")
        if route == DataRoute.IMAGE_CAPTION:
            p.zero_()
            mask.zero_()
        cond = fixed_text_condition(p, mask, d, cat("detail_mask"), cat("detail_ids"))
        images = (
            None
            if route == DataRoute.TEXT_DETAIL
            else cat("images").float() / 127.5 - 1
        )
        return RouteBatch([], cond, images)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--stats", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--micro", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=10000)
    a = ap.parse_args()
    cfg = read("configs/stages.json")
    loss_cfg = read("configs/loss.json")
    stage = cfg["stages"][a.stage]
    probabilities = cfg["rollout" if a.stage == "draft_r" else "base"]
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")
    assert cfg["batch"] % (world * a.micro) == 0
    accum = cfg["batch"] // (world * a.micro)
    cache = Cache(a.cache, cfg[stage["mix"]], a.stats)
    torch.manual_seed(42)
    model = DRAFT(DraftModelConfig(**read("configs/model.json"))).to(device)
    groups = configure_freeze(model)
    opt = torch.optim.AdamW(
        [
            dict(params=groups["decay"], weight_decay=cfg["decay"]),
            dict(params=groups["no_decay"], weight_decay=0.0),
        ],
        lr=cfg["lr"],
        betas=tuple(cfg["betas"]),
        eps=cfg["eps"],
    )
    start = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=True)
        start = ck["step"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        ema = {k: v.to(device) for k, v in ck["ema"].items()}
        del ck
    else:
        ema = {k: p.detach().clone() for k, p in model.named_parameters()}
    if not stage["start"] <= start < stage["end"]:
        raise ValueError("Provide a training checkpoint in the requested step interval")
    net = (
        DDP(model, device_ids=[device.index], find_unused_parameters=True)
        if world > 1
        else model
    )
    a.output.mkdir(parents=True, exist_ok=True)
    for step in range(start + 1, stage["end"] + 1):
        slot = random.Random(42 + step).choices(range(5), probabilities)[0]
        cmd = control(slot, step)
        for group in opt.param_groups:
            group["lr"] = cfg["lr"] * min(1, step / cfg["warmup"])
        opt.zero_grad(set_to_none=True)
        for micro in range(accum):
            seed = 42 + (step * world + rank) * accum + micro
            generator = torch.Generator(device=device).manual_seed(seed)
            batch = cache.batch(a.micro, cmd.route, random.Random(seed), device)
            sync = net.no_sync() if world > 1 and micro + 1 < accum else nullcontext()
            with sync, torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = compute_loss(net, cmd, batch, generator, **loss_cfg)
                (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["clip"], error_if_nonfinite=True
        )
        opt.step()
        with torch.no_grad():
            for k, p in model.named_parameters():
                ema[k].lerp_(p, 1 - cfg["ema"])
        if rank == 0 and step % 100 == 0:
            print(step, slot + 1, loss.item(), flush=True)
        if step % a.save_every == 0 or step == stage["end"]:
            if rank == 0:
                with (a.output / f"{a.stage}-{step}.pt").open("xb") as fp:
                    torch.save(
                        dict(
                            step=step,
                            model=model.state_dict(),
                            optimizer=opt.state_dict(),
                            ema=ema,
                        ),
                        fp,
                    )
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
