#!/usr/bin/env python3
"""Generate Base/Prune-D/Prune-R/Prune-Both/Prune-Random outputs."""

import argparse

from tqdm import tqdm

from maci.ablation import generate_with_ablation, random_head_control
from maci.adapters import load_adapter
from maci.artifacts import HeadSet
from maci.data import pairs_from_jsonl
from maci.evaluation import write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-family", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--image-root")
    parser.add_argument("--head-scores", required=True)
    parser.add_argument(
        "--condition", choices=("base", "driving", "resisting", "both", "random"), required=True
    )
    parser.add_argument("--k-driving", type=int, required=True)
    parser.add_argument("--k-resisting", type=int, default=40)
    parser.add_argument("--joint-k", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    adapter = load_adapter(args.model_family, args.model)
    scores = HeadSet.load(args.head_scores)
    driving, resisting = scores.select(args.k_driving, args.k_resisting)
    if args.condition == "base":
        heads = []
    elif args.condition == "driving":
        heads = driving
    elif args.condition == "resisting":
        heads = resisting
    elif args.condition == "both":
        heads = (
            scores.select(args.joint_k, args.joint_k)[0]
            + scores.select(args.joint_k, args.joint_k)[1]
        )
    else:
        heads = random_head_control(
            len(adapter.layers), adapter.num_heads, len(driving), seed=args.seed
        )
    rows = []
    for pair in tqdm(pairs_from_jsonl(args.pairs, args.image_root)):
        if heads:
            response = generate_with_ablation(adapter, pair.image, pair.conflict_question, heads)
        else:
            response = adapter.generate(adapter.build_inputs(pair.image, pair.conflict_question))
        rows.append(
            {
                "sample_id": pair.sample_id,
                "conflict_type": pair.conflict_type,
                "condition": args.condition,
                "response": response,
            }
        )
    write_jsonl(rows, args.output)


if __name__ == "__main__":
    main()
