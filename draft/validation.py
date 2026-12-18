from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Protocol

TARGET_MIN = 360
TARGET_MAX = 400
HARD_MAX = 400

META_PATTERNS = (
    r"^caption\s*:",
    r"^here (?:is|are)",
    r"^i (?:can see|see)",
    r"<think>",
    r"</?answer>",
    r"^#{1,6}\s",
    r"^[-*]\s",
)


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


@dataclass(frozen=True)
class ValidationResult:
    token_count: int
    word_count: int
    target_length: bool
    hard_limit: bool
    single_paragraph: bool
    no_meta_text: bool
    complete_sentence: bool
    repeated_ngram_ratio: float
    reasons: list[str]

    @property
    def accepted(self) -> bool:
        return not self.reasons

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["accepted"] = self.accepted
        return data


def clean_generation(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) > 1:
        cleaned = cleaned[1:-1].strip()
    cleaned = re.sub(r"^caption\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def count_tokens(tokenizer: TokenizerLike, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def repeated_ngram_ratio(text: str, n: int = 4) -> float:
    words = re.findall(r"[\w'-]+", text.lower())
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[index : index + n]) for index in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(ngrams)


def fit_complete_sentences(tokenizer: TokenizerLike, text: str) -> str:
    token_count = count_tokens(tokenizer, text)
    if token_count <= TARGET_MAX:
        return text
    endings = [match.end() for match in re.finditer(r"[.!?](?:[\"'”’])?(?=\s|$)", text)]
    candidates = [text[:end].strip() for end in endings]
    valid = [
        candidate
        for candidate in candidates
        if TARGET_MIN <= count_tokens(tokenizer, candidate) <= TARGET_MAX
    ]
    return valid[-1] if valid else text


def validate_caption(tokenizer: TokenizerLike, text: str) -> ValidationResult:
    token_count = count_tokens(tokenizer, text)
    word_count = len(re.findall(r"\S+", text))
    paragraphs = [part for part in re.split(r"\n\s*\n", text.strip()) if part.strip()]
    single_paragraph = len(paragraphs) == 1 and "\n" not in text.strip()
    no_meta_text = not any(
        re.search(pattern, text.strip(), re.IGNORECASE | re.MULTILINE)
        for pattern in META_PATTERNS
    )
    complete_sentence = bool(re.search(r"[.!?][\"']?$", text.strip()))
    repeat_ratio = repeated_ngram_ratio(text)
    reasons: list[str] = []
    if token_count < TARGET_MIN:
        reasons.append(f"too_short:{token_count}")
    elif token_count > TARGET_MAX:
        reasons.append(f"too_long:{token_count}")
    if token_count > HARD_MAX:
        reasons.append(f"hard_limit_exceeded:{token_count}")
    if not single_paragraph:
        reasons.append("not_single_paragraph")
    if not no_meta_text:
        reasons.append("meta_text")
    if not complete_sentence:
        reasons.append("incomplete_sentence")
    if repeat_ratio > 0.04:
        reasons.append(f"repetitive:{repeat_ratio:.3f}")
    return ValidationResult(
        token_count=token_count,
        word_count=word_count,
        target_length=TARGET_MIN <= token_count <= TARGET_MAX,
        hard_limit=token_count <= HARD_MAX,
        single_paragraph=single_paragraph,
        no_meta_text=no_meta_text,
        complete_sentence=complete_sentence,
        repeated_ngram_ratio=round(repeat_ratio, 4),
        reasons=reasons,
    )


def candidate_score(result: ValidationResult) -> tuple[int, int, float]:
    format_failures = sum(
        (
            not result.single_paragraph,
            not result.no_meta_text,
            not result.complete_sentence,
        )
    )
    distance = (
        0
        if result.target_length
        else min(
            abs(result.token_count - TARGET_MIN), abs(result.token_count - TARGET_MAX)
        )
    )
    hard_failure = int(not result.hard_limit)
    return hard_failure + format_failures, distance, result.repeated_ngram_ratio
