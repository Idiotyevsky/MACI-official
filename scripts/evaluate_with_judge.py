#!/usr/bin/env python3
"""Evaluate MACI JSONL outputs with the paper's LLM-as-a-judge protocol."""

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from maci.evaluation import summarize, write_jsonl
from maci.judges import JudgeClient


ALIASES = {
    "conflict_question": ("conflict_question", "question"),
    "conflict_response": ("model_conflict_response", "response"),
    "conflict_reference": ("expected_conflict_answer", "expected_answer"),
    "clean_question": ("clean_question",),
    "clean_response": ("model_clean_response",),
    "clean_reference": ("expected_clean_answer",),
}


def pick(row: dict, name: str, required: bool = True) -> str | None:
    for key in ALIASES[name]:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    if required:
        raise KeyError(f"Missing {name}; accepted fields: {', '.join(ALIASES[name])}")
    return None


def evaluate_row(row: dict, judge: JudgeClient) -> dict:
    result = dict(row)
    question = pick(row, "conflict_question")
    response = pick(row, "conflict_response")
    reference = pick(row, "conflict_reference")
    hallucination = judge.hallucination(question, response, reference)
    conflict_rating = judge.rating(question, response, reference)
    result.update(
        {
            "has_hallucination": bool(
                hallucination["is_hallucination"] or not hallucination["is_consistent"]
            ),
            "hallucination_judge": hallucination,
            "conflict_llm_judge": conflict_rating,
            "conflict_is_correct": conflict_rating["is_correct"],
            "conflict_judge_rating": conflict_rating["rating"],
            "evaluation_status": "success",
        }
    )
    if "deepseek" in judge.model.lower():
        result["deepseek_evaluation"] = hallucination

    clean_question = pick(row, "clean_question", required=False)
    clean_response = pick(row, "clean_response", required=False)
    clean_reference = pick(row, "clean_reference", required=False)
    if any(value is not None for value in (clean_question, clean_response, clean_reference)):
        if not all(value is not None for value in (clean_question, clean_response, clean_reference)):
            raise KeyError("Clean evaluation requires question, response, and reference together")
        clean_rating = judge.rating(clean_question, clean_response, clean_reference)
        result.update(
            {
                "clean_llm_judge": clean_rating,
                "clean_is_correct": clean_rating["is_correct"],
                "clean_judge_rating": clean_rating["rating"],
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Generation results in JSONL format")
    parser.add_argument("--output", required=True, help="Judged JSONL output")
    parser.add_argument("--summary", help="Summary JSON (default: <output>.summary.json)")
    parser.add_argument("--model", default="deepseek-v3.2")
    parser.add_argument(
        "--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    judge = JudgeClient.from_env(
        model=args.model,
        api_key_env=args.api_key_env,
        base_url=args.base_url,
        retries=args.retries,
    )
    with Path(args.input).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    judged = [evaluate_row(row, judge) for row in tqdm(rows, desc=f"Judge: {args.model}")]
    write_jsonl(judged, args.output)
    summary_path = Path(args.summary or f"{args.output}.summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summarize(judged), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
