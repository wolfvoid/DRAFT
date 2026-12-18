from __future__ import annotations

import json

PROMPT_VERSION = "grounded-long-caption-v3-360-400"

SYSTEM_PROMPT = """You are a grounded image-generation caption rewriter. Rewrite an existing caption into a precise, richly detailed caption that can condition a text-to-image model.

Treat the attached image as the primary source of visual truth. Use the original caption only when it adds information that is consistent with the image. Preserve supported subjects, counts, actions, poses, expressions, spatial relationships, setting, composition, visual medium, and overall style.

Describe useful visible detail in coherent natural language: foreground, middle ground, background, framing, camera distance, viewpoint, focal hierarchy, lighting direction and quality, shadows, color relationships, materials, textures, depth of field, and clearly legible text. Only add details that are visible or directly supported by the image.

Never invent or guess identities, exact locations, brands, artists, photographers, artwork titles, historical periods, ethnicities, hidden events, motivations, symbolism, or unreadable text. Do not add objects merely to increase length. Avoid empty quality phrases, keyword lists, repeated attributes, and unsupported storytelling. When a detail is uncertain, omit it or use neutral visual wording.

Return exactly one polished English paragraph containing only the rewritten caption. Do not include a title, label, quotation marks, bullet points, Markdown, analysis, token count, or explanation. The final caption must contain at least 360 tokens and at most 400 tokens under this model's tokenizer. Captions below 360 tokens are invalid. Aim very close to 390 tokens while never exceeding 400. Visual accuracy and semantic fidelity take priority over ornamental language."""


def build_initial_prompt(original_caption: str) -> str:
    return f"""Rewrite the original caption using the attached image as primary visual evidence.

Original long caption:
{original_caption.strip()}

Produce one self-contained image-generation caption whose measured length must be 360–400 tokens. Write approximately 390 tokens and do not stop early. Captions below 360 tokens are invalid. Preserve every supported major subject, count, action, relationship, setting, and style. Systematically cover the visible foreground, middle ground, background, subject appearance and pose, relative positions, framing, camera distance, viewpoint, focal hierarchy, lighting direction and softness, shadows, color palette, materials, surface textures, depth, atmosphere, and visible stylistic treatment. Develop each supported dimension with concrete visual wording, but do not invent facts or repeat details. Output only the final single paragraph."""


def build_extension_prompt(
    original_caption: str, candidate: str, token_count: int
) -> str:
    deficit = max(20, 380 - token_count)
    return f"""Write only a short continuation of approximately {deficit} model tokens to append to the existing caption below. Stop after reaching that approximate length. Do not repeat, paraphrase, summarize, introduce, or rewrite any existing sentence. Begin directly with new sentences. Add only visible, image-supported details that the existing caption has not yet covered, such as finer spatial relationships, secondary background structure, lighting transitions, surface texture, edge detail, depth cues, or color interactions. Do not introduce new subjects, identities, events, locations, brands, or unreadable text. Output only the continuation sentences, without labels or quotation marks.

Original source caption:
{original_caption.strip()}

Existing caption ({token_count} tokens):
{candidate.strip()}"""


def build_retry_prompt(
    original_caption: str,
    candidate: str,
    token_count: int,
    reasons: list[str],
) -> str:
    if token_count < 360:
        deficit = 385 - token_count
        instruction = f"Expand the caption by approximately {deficit} tokens so the complete result measures 375 to 395 tokens"
        guidance = (
            "The previous answer is invalid because it is below 380 tokens. Do not merely append one sentence. "
            "Rewrite and develop every applicable image-supported dimension: spatial layers, subject appearance and pose, "
            "relative positions, framing, viewpoint, focal hierarchy, lighting direction and softness, shadows, color "
            "relationships, materials, surface textures, depth, atmosphere, and visible background. Do not add new "
            "subjects, events, identities, locations, brands, or unreadable text."
        )
    else:
        instruction = "Compress the caption into 375 to 395 tokens"
        guidance = (
            "Remove repetition, weak modifiers, meta-language, and low-information phrasing while "
            "preserving all major visual facts and spatial relationships. Do not truncate a sentence."
        )
    reason_text = (
        "; ".join(reasons) if reasons else "token length outside the target range"
    )
    return f"""Revise the previous candidate using the attached image as primary visual evidence.

Original long caption:
{original_caption.strip()}

Previous candidate ({token_count} tokens):
{candidate.strip()}

Validation issue: {reason_text}.

{instruction}. {guidance} Return exactly one natural English paragraph and only the final caption. The final measured length must be 360–400 tokens; below 360 or above 400 is invalid."""


def build_review_prompt(original_caption: str, candidate: str) -> str:
    schema = {
        "subject_consistency": "pass|warn|fail",
        "count_consistency": "pass|warn|fail",
        "action_consistency": "pass|warn|fail",
        "spatial_consistency": "pass|warn|fail",
        "style_consistency": "pass|warn|fail",
        "unsupported_claims": ["string"],
        "missing_major_details": ["string"],
        "repetition": ["string"],
        "pass": True,
        "reasons": ["string"],
    }
    return f"""Audit the candidate caption against the attached image and the original caption. The image is the primary evidence. Identify concrete unsupported claims, altered subject counts, actions, spatial relationships, style errors, major omissions, and repetition. Do not rewrite the caption. Return valid JSON only, matching this schema:
{json.dumps(schema, ensure_ascii=False)}

Original caption:
{original_caption.strip()}

Candidate caption:
{candidate.strip()}"""


def build_shorten_prompt(detail: str) -> str:
    return f"""You reconstruct natural image-generation prompts from detailed image captions.

Imagine how an ordinary person would describe the image they want to create with an AI image generator. Write a real human request, not a professional description or condensed caption. Use simple, everyday English and one to three short, clear sentences. Preserve the main subject, defining appearance, important objects, background, and style, but remove incidental details. Do not invent information.

Use natural phrases such as "with", "wearing", "next to", and "in front of" when useful. Avoid poetic or exaggerated language, long adjective chains, and phrases such as "featuring", "showcasing", "highlighting", "capturing the essence of", "adorned with", "set against", or "exuding".

Return only the final English image-generation prompt. It must contain 30 to 45 English words inclusive; silently count the words and rewrite it if needed. Do not include labels, quotation marks, explanations, or formatting.

# Human Intent Reconstruction

Your output should sound like a real person's request to an AI image generator, not a description of an existing photograph.

Imagine that the person has a visual idea in mind but has not created the image yet.

Express what they want to create, including the main subject, important visual details, and desired appearance.

Use natural request language when appropriate, such as "Create", "Show", "Make it", "Add", or "I want".

Do not mechanically describe what is located in each part of the finished image.

Avoid observational phrases such as "the background shows", "the image highlights", or "the composition features".

When possible, turn observations into creative instructions.

For example:

Caption-like:
"A yellow kettle sits on a white surface. Its glossy body reflects the light."

Human-like:
"A glossy yellow kettle with a black handle. Show it against a clean white background, like a product photo."

Caption-like:
"A motorcycle is parked in a lot. Trees and power lines are visible behind it."

Human-like:
"A realistic photo of a motorcycle parked outside on a sunny day."

Keep the language simple and conversational. Use 1–3 short sentences when appropriate.

Vary the way prompts are written. Some can be simple descriptions, while others can be direct image-generation requests.

Do not invent information or remove important visual characteristics just to make the wording more conversational.

Detailed caption:
{detail}"""


COMPRESS_SHORT = """Please compress the following image caption into one short natural image-generation prompt.

Requirements:
- Keep only the most visually important content.
- Preserve subject, key attributes, scene, style, and important actions if present.
- Remove redundancy, lists, hashtags, metadata, and explanatory wording.
- Write one single fluent sentence in English.
- Target at most 30 words.
- Output only the prompt text.

Caption:
```
{caption}
```"""

EXPAND_BLIP = """You are an expert visual caption writer for image generation research.

You will receive:
1. A reference image.
2. A short original caption that may be incomplete.

Write one dense English paragraph of about 180-220 words.

Requirements:
- Keep the description strictly faithful to the visible image.
- Use the original caption only as a weak hint; if it is incomplete, rely on the image.
- Focus on concrete visible content with high information density.
- Describe in this order when possible: main subject, clothing or surface appearance, pose or action, nearby objects, background environment, lighting, color, texture, spatial layout, and composition.
- Prefer specific nouns and adjectives over abstract interpretation.
- Avoid mood summary, aesthetic judgment, symbolic interpretation, or cinematic praise.
- Avoid phrases such as: inviting, lively, peaceful, dreamlike, surreal atmosphere, quiet awe, striking contrast, sense of wonder, cinematic effect, majestic, ethereal, mystical, dramatic effect.
- Do not infer hidden intention, psychology, blessing, contemplation, symbolism, or story unless directly visible.
- Do not mention "image", "picture", "photo", "frame", "the caption says", or any process wording.
- Do not use bullet points.
- Do not invent unsupported details.
- Output only the paragraph.

Original caption:
```
{caption}
```"""
