#!/usr/bin/env python3
"""Run MACI over a paired MMMC/SCI-style JSONL and save judge-ready outputs."""

import argparse
from dataclasses import asdict

from tqdm import tqdm

from maci.adapters import load_adapter
from maci.artifacts import HeadSet
from maci.data import pairs_from_jsonl
from maci.evaluation import write_jsonl
from maci.intervention import MACI
from maci.probe import ConflictProbe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-family", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--image-root")
    parser.add_argument("--head-scores", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--k-driving", type=int, required=True)
    parser.add_argument("--k-resisting", type=int, default=40)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=-1)
    args = parser.parse_args()

    adapter = load_adapter(args.model_family, args.model)
    driving, resisting = HeadSet.load(args.head_scores).select(args.k_driving, args.k_resisting)
    method = MACI(
        adapter,
        ConflictProbe.load(args.probe),
        driving,
        resisting,
        threshold=args.threshold,
    )
    pairs = list(pairs_from_jsonl(args.pairs, args.image_root))
    if args.limit > 0:
        pairs = pairs[: args.limit]
    rows = []
    for pair in tqdm(pairs, desc="MACI inference"):
        result = method.generate(
            pair.image, pair.conflict_question, max_new_tokens=args.max_new_tokens
        )
        rows.append(
            {
                "sample_id": pair.sample_id,
                "conflict_type": pair.conflict_type,
                "question": pair.conflict_question,
                "expected_answer": pair.conflict_answer,
                "response": result.text,
                **{key: value for key, value in asdict(result).items() if key != "text"},
            }
        )
    write_jsonl(rows, args.output)


if __name__ == "__main__":
    main()
