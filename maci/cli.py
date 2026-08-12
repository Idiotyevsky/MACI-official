from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .adapters import load_adapter
from .artifacts import HeadSet
from .config import MACIConfig
from .intervention import MACI
from .probe import ConflictProbe, train_lasso_probe


def _train_probe(args) -> None:
    train = np.load(args.train)
    val = np.load(args.val)
    head_names = json.loads(Path(args.head_names).read_text(encoding="utf-8"))
    probe = train_lasso_probe(
        train["x"],
        train["y"],
        val["x"],
        val["y"],
        head_names=head_names,
        aggregation=args.aggregation,
        seed=args.seed,
    )
    probe.save(args.output)
    print(json.dumps(probe.validation_metrics, indent=2))


def _select_heads(args) -> None:
    files = sorted(Path(args.input).rglob("sample_*.json"))
    artifact = HeadSet.from_sample_files(
        files, model_family=args.model_family, model_name=args.model_name
    )
    artifact.save(args.output)
    driving, resisting = artifact.select(args.k_driving, args.k_resisting)
    print(json.dumps({"driving": driving, "resisting": resisting}, indent=2))


def _generate(args) -> None:
    cfg = MACIConfig.load(args.config)
    adapter = load_adapter(
        cfg.model.family,
        cfg.model.name_or_path,
        dtype=cfg.model.dtype,
        device_map=cfg.model.device_map,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    heads = HeadSet.load(args.head_scores)
    driving, resisting = heads.select(cfg.k_driving, cfg.k_resisting)
    probe = ConflictProbe.load(args.probe)
    method = MACI(
        adapter,
        probe,
        driving,
        resisting,
        activation_scale=cfg.activation_scale,
        threshold=cfg.threshold,
    )
    result = method.generate(
        Image.open(args.image).convert("RGB"),
        args.question,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="maci", description="MACI research toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    select = sub.add_parser(
        "select-heads", help="Average legacy patching files and select signed heads"
    )
    select.add_argument("--input", required=True)
    select.add_argument("--output", required=True)
    select.add_argument("--model-family", required=True)
    select.add_argument("--model-name", default="unknown")
    select.add_argument("--k-driving", type=int, required=True)
    select.add_argument("--k-resisting", type=int, default=40)
    select.set_defaults(func=_select_heads)

    train = sub.add_parser("train-probe", help="Fit the paper's Lasso logistic conflict probe")
    train.add_argument("--train", required=True, help="NPZ with x and y arrays")
    train.add_argument("--val", required=True, help="NPZ with x and y arrays")
    train.add_argument("--head-names", required=True, help="JSON list of resisting head names")
    train.add_argument("--output", required=True)
    train.add_argument("--aggregation", choices=("mean", "concat"), default="mean")
    train.add_argument("--seed", type=int, default=0)
    train.set_defaults(func=_train_probe)

    generate = sub.add_parser("generate", help="Run conflict-aware generation")
    generate.add_argument("--config", required=True)
    generate.add_argument("--head-scores", required=True)
    generate.add_argument("--probe", required=True)
    generate.add_argument("--image", required=True)
    generate.add_argument("--question", required=True)
    generate.add_argument("--max-new-tokens", type=int, default=64)
    generate.set_defaults(func=_generate)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
