"""Train FV-Graph 2 on the released synthetic subset, without private corpora.

This produces a NEW experiment. Historical models also saw weak real-cache
training requests, so public-only retraining need not reproduce their metrics.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from fvgraph.dataset import load_dataset
from fvgraph.advantage import train_advantage
from fvgraph.learning import evaluate, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 37])
    parser.add_argument("--output", type=Path, default=ROOT / "runs/public_train")
    parser.add_argument("--include-no-feedback", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(1)
    data = load_dataset(ROOT / "data/public_synthetic")
    splits = {s: [e for e in data if e.split == s] for s in ("train", "validation", "test")}
    config = json.loads((ROOT / "configs/public.json").read_text(encoding="utf-8"))
    models, selected = {}, {}
    for seed in args.seeds:
        models[str(seed)], selected[str(seed)] = train_advantage(
            splits["train"], splits["validation"], seed=seed, epochs=args.epochs,
            folder=args.output / f"seed{seed}", config=config)
    if args.include_no_feedback:
        models["no_feedback"], selected["no_feedback"] = train_advantage(
            splits["train"], splits["validation"], seed=args.seeds[0], epochs=args.epochs,
            folder=args.output / "no_feedback", config=config, feedback=False)
    args.output.mkdir(parents=True, exist_ok=True)
    # Test outcomes are evaluated only after every model is selected on validation.
    (args.output / "frozen_selection.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    metrics = {name: summarize(evaluate(splits["test"], policy, config=config)) for name, policy in models.items()}
    (args.output / "summary.json").write_text(json.dumps(dict(scope="Public synthetic-only new training run", results=metrics), indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
