import re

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
STOP = set(
    "a an the of in on at to with and or is are was were it its this that these those for by from as into over under near next up down out off than then there their his her they them he she be been being has have had do does did not no very just some any each one two three four five six seven eight nine ten photo picture image shot view scene style".split()
) | set(COLORS)


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def stem(word):
    for suffix in ("ing", "es", "s", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def elements(prompt):
    tokens = words(prompt)
    low = " ".join(tokens)
    colors = sorted({word for word in tokens if word in COLORS})
    counts = sorted(
        {
            word
            for word in tokens
            if word in NUMBERS or (word.isdigit() and 1 <= int(word) <= 10)
        }
    )
    positions = sorted(
        {
            name
            for name, forms in POSITIONS.items()
            if any(re.search(r"\b" + re.escape(form) + r"\b", low) for form in forms)
        }
    )
    content = sorted(
        {stem(word) for word in tokens if word not in STOP and len(word) > 2}
    )
    return {"color": colors, "count": counts, "position": positions, "content": content}


def kept(category, item, text):
    tokens = words(text)
    low = " ".join(tokens)
    if category == "color":
        return (
            item in tokens
            or (item in ("gray", "grey") and ("gray" in tokens or "grey" in tokens))
            or (item in ("gold", "golden") and ("gold" in tokens or "golden" in tokens))
        )
    if category == "count":
        number = NUMBERS.get(item, item)
        names = [name for name, digit in NUMBERS.items() if digit == number]
        return number in tokens or any(name in tokens for name in names)
    if category == "position":
        return any(
            re.search(r"\b" + re.escape(form) + r"\b", low) for form in POSITIONS[item]
        )
    return item in {stem(word) for word in tokens}


def retention(prompts, texts):
    rows = []
    for prompt, text in zip(prompts, texts):
        found = elements(prompt)
        row = {}
        for category, items in found.items():
            row[category] = [(item, kept(category, item, text)) for item in items]
        rows.append(row)
    return rows


def micro(rows, category):
    pairs = [flag for row in rows for _, flag in row[category]]
    return (sum(pairs) / len(pairs) if pairs else float("nan")), len(pairs)


def all_kept(rows):
    values = []
    for row in rows:
        flags = [
            flag
            for category in ("color", "count", "position")
            for _, flag in row[category]
        ]
        if flags:
            values.append(all(flags))
    return (sum(values) / len(values) if values else float("nan")), len(values)


def apply_edit(text: str, edit: dict) -> tuple[str, int]:
    count = 0
    pairs = {
        str(source).lower(): str(target) for source, target in edit.get("replace", [])
    }
    if pairs:
        pattern = re.compile(
            r"\b("
            + "|".join(re.escape(key) for key in sorted(pairs, key=len, reverse=True))
            + r")\b",
            re.IGNORECASE,
        )

        def swap(match: re.Match) -> str:
            nonlocal count
            count += 1
            source, target = match.group(0), pairs[match.group(0).lower()]
            return target.capitalize() if source[:1].isupper() else target

        text = pattern.sub(swap, text)
    if edit.get("prepend"):
        text = edit["prepend"].strip() + " " + text
    if edit.get("append"):
        text = text.rstrip() + " " + edit["append"].strip()
    return text, count


def distinct(token_lists: list[list[int]], order: int) -> float:
    grams, total = set(), 0
    for ids in token_lists:
        for index in range(len(ids) - order + 1):
            grams.add(tuple(ids[index : index + order]))
            total += 1
    return len(grams) / max(total, 1)


def text_metrics(
    predictions: list[str],
    references: list[str],
    eos_flags: list[bool],
    token_ids: list[list[int]],
    reference_lengths: list[int],
) -> dict[str, float]:
    import sacrebleu
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = [
        scorer.score(reference, prediction)
        for prediction, reference in zip(predictions, references)
    ]
    lengths = [len(ids) for ids in token_ids]
    repetition = [
        sum(left == right for left, right in zip(ids, ids[1:])) / max(len(ids) - 1, 1)
        for ids in token_ids
    ]
    return {
        "count": len(predictions),
        "bleu": sacrebleu.corpus_bleu(predictions, [references]).score,
        "bleu_lowercase": sacrebleu.corpus_bleu(
            predictions, [references], lowercase=True
        ).score,
        "rouge1": 100 * sum(item["rouge1"].fmeasure for item in scores) / len(scores),
        "rouge2": 100 * sum(item["rouge2"].fmeasure for item in scores) / len(scores),
        "rougeL": 100 * sum(item["rougeL"].fmeasure for item in scores) / len(scores),
        "length_mean": sum(lengths) / len(lengths),
        "reference_length_mean": sum(reference_lengths) / len(reference_lengths),
        "eos_rate": sum(eos_flags) / len(eos_flags),
        "adjacent_repetition_rate": sum(repetition) / len(repetition),
        "distinct_1": distinct(token_ids, 1),
        "distinct_2": distinct(token_ids, 2),
    }
