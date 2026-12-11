"""Public-only training; deliberately contains NO test evaluation."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from fvgraph.dataset import load_dataset
from fvgraph.advantage import train_advantage
from fvgraph.ppo import train_ppo
from fvgraph.qlearning import train_double_q
from fvgraph.rollout_value import train_rollout_value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("original", "ppo", "ppo_base", "doubleq", "doubleq_base", "rollout", "rollout_base"), required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-feedback", action="store_true")
    parser.add_argument("--sparse", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1: parser.error("epochs must be positive")
    torch.set_num_threads(1)
    data = load_dataset(ROOT / "data/public_synthetic")
    train = [e for e in data if e.split == "train"]
    val = [e for e in data if e.split == "validation"]
    config = json.loads((ROOT / "configs/public.json").read_text(encoding="utf-8"))
    common = dict(seed=args.seed, epochs=args.epochs, folder=args.output, config=config, feedback=not args.no_feedback)
    if args.algorithm == "original":
        _, selected = train_advantage(train, val, **common)
        (args.output / "selection.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    elif args.algorithm.startswith("rollout"):
        train_rollout_value(train, val, rich=args.algorithm == "rollout", **common)
    elif args.algorithm.startswith("doubleq"):
        train_double_q(train, val, rich=args.algorithm == "doubleq", **common)
    else:
        train_ppo(train, val, rich=args.algorithm == "ppo", dense=not args.sparse, **common)


if __name__ == "__main__": main()
