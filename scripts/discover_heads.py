#!/usr/bin/env python3
"""Run paper-aligned causal head discovery from a prepared prototype JSONL."""

import argparse

from maci.adapters import load_adapter
from maci.causal import CausalHeadDiscoverer, PrototypePair, divergence_token_ids
from maci.data import pairs_from_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-family", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--image-root")
    parser.add_argument("--output", required=True)
    parser.add_argument("--raw-output")
    parser.add_argument("--limit", type=int, default=256)
    args = parser.parse_args()

    pairs = list(pairs_from_jsonl(args.pairs, args.image_root))[: args.limit]
    for pair in pairs:
        if not pair.hallucinated_target or not pair.factual_target:
            raise ValueError(
                f"Prototype {pair.sample_id!r} is missing hallucinated_target or "
                "factual_target. These causal targets must be supplied separately "
                "from conflict_answer and clean_answer, which are evaluation references."
            )

    adapter = load_adapter(args.model_family, args.model)
    prototypes = []
    for pair in pairs:
        shared, hall_id, fact_id = divergence_token_ids(
            adapter.processor.tokenizer,
            "",
            pair.hallucinated_target,
            pair.factual_target,
        )
        prototypes.append(
            PrototypePair(
                pair.image,
                pair.clean_question,
                pair.conflict_question,
                hall_id,
                fact_id,
                shared,
                pair.sample_id,
            )
        )
    artifact = CausalHeadDiscoverer(adapter).run(
        prototypes,
        model_family=args.model_family,
        model_name=args.model,
        output_jsonl=args.raw_output,
    )
    artifact.save(args.output)


if __name__ == "__main__":
    main()
