"""Generate matched variants, compute text metrics, or score paired edits."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from draft.annotate import chat
from draft.pipeline import Pipeline
from draft.prepare import rows
from draft.terms import all_kept, apply_edit, retention, text_metrics


def stable_seed(benchmark, prompt_id, sample_index, stage, base=42):
    payload = f"{base}\0{benchmark}\0{prompt_id}\0{sample_index}\0{stage}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


COLORS = [
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
    "gray",
    "grey",
    "silver",
    "golden",
    "gold",
]
NUMBERS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
POSITIONS = {
    "left": ["left"],
    "right": ["right"],
    "above": ["above", "over", "atop", "on top of", "overhead"],
    "below": ["below", "under", "beneath", "underneath"],
    "behind": ["behind"],
    "front": ["in front of", "front"],
    "beside": ["beside", "next to", "alongside", "adjacent", "near"],
}


def lex_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def check_retention(prompt: str, expansion: str) -> list[str]:
    p_toks = lex_words(prompt)
    p_low = " ".join(p_toks)
    e_toks = lex_words(expansion)
    e_low = " ".join(e_toks)
    missing = []
    for c in sorted({w for w in p_toks if w in COLORS}):
        ok = c in e_toks or (
            c in ("gray", "grey") and ("gray" in e_toks or "grey" in e_toks)
        )
        if not ok:
            missing.append(f"color:{c}")
    for n in sorted(
        {w for w in p_toks if w in NUMBERS or (w.isdigit() and 1 <= int(w) <= 10)}
    ):
        digit = NUMBERS.get(n, n)
        names = [k for k, v in NUMBERS.items() if v == digit]
        if digit not in e_toks and not any(k in e_toks for k in names):
            missing.append(f"count:{n}")
    for pos, forms in POSITIONS.items():
        if any(re.search(r"\b" + re.escape(f) + r"\b", p_low) for f in forms):
            if not any(re.search(r"\b" + re.escape(f) + r"\b", e_low) for f in forms):
                missing.append(f"position:{pos}")
    return missing


def expand(a, p, tokenizer):
    hint = ""
    for n in range(a.rounds):
        txt = chat(
            a.expander_url,
            a.expander,
            EXPAND_SYSTEM,
            "Prompt: " + p + hint,
            temperature=0.4 if n == 0 else 0.25,
            seed=42 + n,
            max_tokens=260,
        )
        missing = check_retention(p, txt)
        long = len(tokenizer.encode(txt, add_special_tokens=True)) > 240
        if not missing and not long and len(txt.split()) >= 45:
            break
        hint = "\nPreserve these elements: " + ", ".join(missing) if missing else ""
        if long:
            hint += "\nKeep the paragraph strictly under 125 words."
    return txt


def score_text(records):
    assert len(records) == 512 and len({x["prompt"] for x in records}) == 512
    predictions = [r["prediction"] for r in records]
    refs = [r["reference"] for r in records]
    scores = text_metrics(
        predictions,
        refs,
        [r["has_eos"] for r in records],
        [r["token_ids"] for r in records],
        [r["reference_length"] for r in records],
    )
    rate, n = all_kept(retention([r["prompt"] for r in records], predictions))
    if n != 329:
        raise ValueError(f"Expected 329 eligible prompts, got {n}")
    scores.update(retention=rate, eligible=n)
    return scores


def paired(pipe, task, r, index, out):
    p = r["prompt"]
    if task == "attributes":
        images = {k: pipe.render(p, r["d_" + k], 420000 + index) for k in ("a", "b")}
        texts = [r["q_a"], r["q_b"]]
    else:
        t, i = r["text_seed"], r["image_seed"]
        d = pipe.sample(p, t)
        text = pipe.readout(p, d)["prediction"]
        edited, n = apply_edit(text, r["edit"])
        target, _ = apply_edit(p, r["edit"])
        images = dict(
            original=pipe.render(p, d, i),
            reencoded=pipe.render(p, text, i),
            edited=pipe.render(p, edited, i),
            direct=pipe.render(target, pipe.sample(target, t), i),
        )
        texts = [p, target]
        r.update(replacements=n, readout=text, edited_text=edited)
    files = {k: f"{index:05}-{k}.png" for k in images}
    for k, v in images.items():
        v.save(out / files[k])
    return dict(**r, files=files, texts=texts)


def score_pairs(folder, device, clip):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    net = CLIPModel.from_pretrained(clip).to(device).eval()
    proc = CLIPProcessor.from_pretrained(clip)
    results = []
    with torch.no_grad():
        for r in rows(folder / "records.jsonl"):
            keys = list(r["files"])
            images = [
                Image.open(folder / f).convert("RGB") for f in r["files"].values()
            ]
            inputs = proc(
                text=r["texts"],
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)
            output = net(**inputs)
            features = dict(zip(keys, output.image_embeds))
            delta = output.text_embeds[1] - output.text_embeds[0]
            if "a" in keys:
                results.append(
                    {"attribute": float((features["b"] - features["a"]) @ delta > 0)}
                )
            else:
                origin = features["original"]
                stats = {
                    k: float((features[k] - origin) @ delta > 0)
                    for k in ["direct", "edited"]
                }
                if all(stats.values()):
                    stats.update(
                        {
                            k + "_preservation": float(features[k] @ origin)
                            for k in ("direct", "edited")
                        }
                    )
                results.append(stats)
    for k in sorted(set().union(*results)):
        values = [r[k] for r in results if k in r]
        print(k, len(values), sum(values) / len(values))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "task",
        choices=[
            "text",
            "score-text",
            "edits",
            "attributes",
            "score-pairs",
            "geneval",
            "dpg",
            "genai",
            "tiif",
        ],
    )
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--model")
    ap.add_argument("--variant", default="draft", choices=["draft", "draft_r"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--samples", type=int)
    ap.add_argument(
        "--condition",
        choices=["continuous", "empty", "reencode", "d-only", "external"],
        default="continuous",
    )
    ap.add_argument("--expander-url")
    ap.add_argument("--rounds", type=int, choices=range(1, 5), default=1)
    ap.add_argument("--expander", default="Qwen3.8-27B")
    ap.add_argument("--clip", default="openai/clip-vit-large-patch14")
    a = ap.parse_args()
    if a.task == "score-text":
        print(json.dumps(score_text(list(rows(a.input))), indent=2))
        return
    if a.task == "score-pairs":
        return score_pairs(a.input, a.device, a.clip)
    if not a.out or not a.model:
        ap.error("Generation requires --out and --model")
    pipe = Pipeline(a.model, a.variant, a.device)
    if a.steps:
        pipe.steps = a.steps
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / "records.jsonl").open("x") as log:

        def record(r):
            print(json.dumps(r, ensure_ascii=False), file=log, flush=True)

        for i, r in enumerate(rows(a.input)):
            p = r["prompt"]
            if a.task in ("edits", "attributes"):
                record(paired(pipe, a.task, r, i, a.out))
                continue
            if a.task == "text":
                d = pipe.sample(p, 42 + i)
                result = pipe.readout(p, d)
                length = len(
                    pipe.encoder.tokenizer.encode(
                        r["reference"], add_special_tokens=False
                    )
                )
                record(dict(**r, **result, reference_length=length))
                continue
            ident = r.get("prompt_id", r.get("id", i))
            dest = a.out / f"{i:05}"
            (dest / "samples").mkdir(parents=True)
            (dest / "metadata.jsonl").write_text(json.dumps(r) + "\n")
            if a.condition == "external":
                expansion = r.get("expansion")
                if not expansion:
                    if not a.expander_url:
                        ap.error("Supply expansion fields or --expander-url")
                    expansion = expand(a, p, pipe.encoder.tokenizer)
            for j in range(a.samples or (4 if a.task in ("geneval", "dpg") else 1)):
                if a.task == "tiif":
                    t, b = [
                        stable_seed(
                            "tiif", r["dimension"], str(r["index"]), r["description"], k
                        )
                        for k in ("text", "image")
                    ]
                elif a.task == "genai":
                    t = b = 20261115 + int(ident) + j
                else:
                    slug = "dpg-bench" if a.task == "dpg" else a.task
                    t, b = [stable_seed(slug, ident, j, k) for k in ("text", "image")]
                mode = a.condition
                if mode == "external":
                    d, mode = expansion, "continuous"
                elif mode == "empty":
                    d = None
                else:
                    d = pipe.sample(p, t)
                img = pipe.render(p, d, b, mode)
                path = dest / "samples" / f"{j:05}.png"
                img.save(path)
                if a.task == "tiif":
                    dim, desc = r["dimension"], r["description"]
                    if not re.fullmatch(r"[\w-]+", dim) or desc not in (
                        "short_description",
                        "long_description",
                    ):
                        raise ValueError("Invalid TIIF dimension")
                    target = (
                        a.out
                        / "images"
                        / dim
                        / a.variant
                        / desc
                        / f"{int(r['index'])}.png"
                    )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    img.save(target)
                record(
                    dict(
                        prompt=p,
                        id=ident,
                        sample=j,
                        image=str(path.relative_to(a.out)),
                        text_seed=t,
                        image_seed=b,
                        condition=a.condition,
                        expansion=d if isinstance(d, str) else None,
                    )
                )


EXPAND_SYSTEM = "You are an expert visual prompt expander for text-to-image diffusion models. Rewrite the user's short image prompt into one single vivid, coherent visual paragraph of 105 to 145 words. STRICT RULES: (1) Preserve EVERY object, exact count, exact color, and exact spatial relation from the prompt without altering or dropping any of them. (2) Do not invent extra countable foreground objects of the same categories. (3) Enrich texture, lighting, material, framing, and natural background coherence. (4) Output ONLY the expanded English description paragraph with no bullet points, no quotes, and no preamble."

if __name__ == "__main__":
    main()
