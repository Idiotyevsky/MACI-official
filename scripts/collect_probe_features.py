#!/usr/bin/env python3
"""Collect clean/conflict features from resisting heads into train-ready NPZ."""

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from maci.adapters import load_adapter
from maci.artifacts import HeadSet
from maci.data import pairs_from_jsonl
from maci.features import extract_feature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-family", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--image-root")
    parser.add_argument("--head-scores", required=True)
    parser.add_argument("--k-resisting", type=int, default=40)
    parser.add_argument("--aggregation", choices=("mean", "concat"), default="mean")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=-1)
    args = parser.parse_args()

    adapter = load_adapter(args.model_family, args.model)
    _, heads = HeadSet.load(args.head_scores).select(0, args.k_resisting)
    pairs = list(pairs_from_jsonl(args.pairs, args.image_root))
    if args.limit > 0:
        pairs = pairs[: args.limit]
    x, y = [], []
    for pair in tqdm(pairs):
        x.append(
            extract_feature(
                adapter, pair.image, pair.clean_question, heads, aggregation=args.aggregation
            )
        )
        y.append(0)
        x.append(
            extract_feature(
                adapter, pair.image, pair.conflict_question, heads, aggregation=args.aggregation
            )
        )
        y.append(1)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, x=np.stack(x), y=np.asarray(y, dtype=np.int64))
    Path(args.output).with_suffix(".heads.json").write_text(
        json.dumps([f"L{layer}_H{head}" for layer, head in heads], indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
