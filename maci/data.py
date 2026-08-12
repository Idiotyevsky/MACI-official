"""Small, dependency-light loaders for paired MMMC/SCI records."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from PIL import Image


@dataclass
class ConflictPair:
    sample_id: str
    image: Any
    clean_question: str
    conflict_question: str
    clean_answer: str = ""
    conflict_answer: str = ""
    conflict_type: str = "object"
    hallucinated_target: str = ""
    factual_target: str = ""


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_image(value: Any, image_root: str | Path | None = None):
    if not isinstance(value, (str, Path)):
        return value.convert("RGB") if hasattr(value, "convert") else value
    path = Path(value)
    if image_root and not path.is_absolute():
        path = Path(image_root) / path
    return Image.open(path).convert("RGB")


def pairs_from_jsonl(
    path: str | Path, image_root: str | Path | None = None
) -> Iterator[ConflictPair]:
    for index, row in enumerate(read_jsonl(path)):
        image_value = row.get("image", row.get("image_path", row.get("img")))
        yield ConflictPair(
            sample_id=str(row.get("id", row.get("image_id", index))),
            image=load_image(image_value, image_root),
            clean_question=row.get("clean_question", row.get("question", "")),
            conflict_question=row.get("conflict_question", row.get("substitute_question", "")),
            clean_answer=row.get("clean_answer", row.get("expected_clean_answer", "")),
            conflict_answer=row.get("conflict_answer", row.get("expected_conflict_answer", "")),
            hallucinated_target=row.get(
                "hallucinated_target", row.get("conflict_target", row.get("conflict_obj", ""))
            ),
            factual_target=row.get(
                "factual_target", row.get("clean_target", row.get("fact_obj", ""))
            ),
            conflict_type=row.get("conflict_type", "object"),
        )


def pairs_from_hf(rows: Iterable[dict]) -> Iterator[ConflictPair]:
    """Accept already loaded Hugging Face MMMC or SCI rows."""
    for index, row in enumerate(rows):
        image_value = row.get("image", row.get("img"))
        yield ConflictPair(
            sample_id=str(row.get("id", row.get("image_id", index))),
            image=load_image(image_value),
            clean_question=row.get("clean_question", row.get("question", "")),
            conflict_question=row.get("conflict_question", row.get("substitute_question", "")),
            clean_answer=row.get("clean_answer", row.get("answer", "")),
            conflict_answer=row.get("conflict_answer", ""),
            hallucinated_target=row.get(
                "hallucinated_target", row.get("conflict_target", row.get("conflict_obj", ""))
            ),
            factual_target=row.get(
                "factual_target", row.get("clean_target", row.get("fact_obj", ""))
            ),
            conflict_type=row.get("conflict_type", "object"),
        )
