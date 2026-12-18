"""Reconstruct missing PDI fields using user-supplied chat-completion endpoints."""

import argparse
import base64
import json
import mimetypes
import os
import re
import urllib.request
from pathlib import Path

from draft.prompts import (
    COMPRESS_SHORT,
    EXPAND_BLIP,
    SYSTEM_PROMPT,
    build_initial_prompt,
    build_review_prompt,
    build_shorten_prompt,
)
from draft.validation import META_PATTERNS, repeated_ngram_ratio, validate_caption

MODELS = {
    "blip3o": "Qwen3.6-27B",
    "sharegpt4o": "Qwen3.6-27B",
    "flux_reason_6m": "Qwen3.8-27B",
    "synthetic": "Qwen3.8-27B",
    "journeydb": "Qwen3.8-27B",
}


def chat(
    url,
    model,
    system,
    text,
    image=None,
    temperature=0.0,
    key_env="DRAFT_API_KEY",
    seed=None,
    max_tokens=1024,
):
    content = [{"type": "text", "text": text}]
    if image:
        mime = mimetypes.guess_type(str(image))[0] or "image/jpeg"
        b64 = base64.b64encode(image.read_bytes()).decode()
        content.insert(
            0, {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
        )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": content},
    ]
    headers = {"Content-Type": "application/json"}
    if key := os.getenv(key_env):
        headers["Authorization"] = "Bearer " + key
    body = dict(
        model=model, messages=messages, temperature=temperature, max_tokens=max_tokens
    )
    if seed is not None:
        body.update(seed=seed, top_p=0.9)
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def short_valid(text):
    return (
        30 <= len(text.split()) <= 45
        and "\n" not in text
        and not any(re.search(p, text, re.I) for p in META_PATTERNS)
        and 1 <= len(re.split(r"(?<=[?!.])\s+", text)) <= 3
        and repeated_ngram_ratio(text) <= 0.04
    )


def verify(args, image, caption, candidate):
    reply = chat(
        args.judge_url,
        args.judge,
        "Return JSON only.",
        build_review_prompt(caption, candidate),
        image,
        key_env="DRAFT_JUDGE_KEY",
    )
    try:
        report = json.loads(reply.removeprefix("```json").removesuffix("```").strip())
        return report["pass"] is True and "fail" not in report.values()
    except (KeyError, TypeError, ValueError):
        return False


def annotate(args, r, tokenizer):
    source = args.source
    model = args.model or MODELS[source]
    image = args.images / r["image"]
    result = dict(sample_id=r["sample_id"], source=source)
    fields = {
        "synthetic": ["detail"],
        "journeydb": ["detail"],
        "blip3o": ["detail", "prompt"],
        "sharegpt4o": ["prompt"],
        "flux_reason_6m": [] if r.get("prompt") else ["prompt"],
    }[source]
    for key in fields:
        long = key == "detail"
        original = r["caption"] if long or source == "blip3o" else r["detail"]
        question = (
            build_initial_prompt(original) if long else build_shorten_prompt(original)
        )
        early = source in ("blip3o", "sharegpt4o")
        if early:
            question = (EXPAND_BLIP if long else COMPRESS_SHORT).format(
                caption=original
            )
        for attempt in range(args.retries + 1):
            text = chat(
                args.url,
                model,
                "Follow the caption instructions."
                if early
                else SYSTEM_PROMPT
                if long
                else "Write only the prompt.",
                question,
                image if long else None,
                0.4 + 0.05 * attempt,
            )
            valid = (
                validate_caption(tokenizer, text).accepted
                if long
                else short_valid(text)
            )
            if early:
                valid = (
                    180 <= len(text.split()) <= 220
                    if long
                    else 1 <= len(text.split()) <= 30
                )
                valid = (
                    valid
                    and "\n" not in text
                    and repeated_ngram_ratio(text) <= 0.04
                    and not any(re.search(p, text, re.I) for p in META_PATTERNS)
                )
            if valid and verify(args, image, original, text):
                result[key] = text
                break
        else:
            return None
    result["prompt_origin"] = "condensed" if "prompt" in result else "upstream"
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=MODELS, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model")
    ap.add_argument("--judge-url", required=True)
    ap.add_argument("--judge", default="InternVL3.5-38B")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--retries", type=int, choices=range(2, 6), default=3)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    accepted = rejected = 0
    with a.input.open() as stream, a.output.open("x") as out:
        for line in stream:
            row = annotate(a, json.loads(line), tok)
            if row:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                accepted += 1
            else:
                rejected += 1
    print(dict(accepted=accepted, rejected=rejected))


if __name__ == "__main__":
    main()
