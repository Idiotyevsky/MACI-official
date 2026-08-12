"""Evaluation helpers independent of any proprietary LLM judge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def summarize(rows: Iterable[dict]) -> dict[str, float | int]:
    rows = list(rows)
    valid_hall = [x for x in rows if x.get("is_hallucination") is not None]
    valid_acc = [x for x in rows if x.get("clean_is_correct") is not None]
    valid_rating = [x for x in rows if x.get("rating") is not None]
    return {
        "num_samples": len(rows),
        "hallucination_rate": sum(bool(x["is_hallucination"]) for x in valid_hall) / len(valid_hall)
        if valid_hall
        else float("nan"),
        "clean_accuracy": sum(bool(x["clean_is_correct"]) for x in valid_acc) / len(valid_acc)
        if valid_acc
        else float("nan"),
        "mean_rating": sum(float(x["rating"]) for x in valid_rating) / len(valid_rating)
        if valid_rating
        else float("nan"),
    }


def write_jsonl(rows: Iterable[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
