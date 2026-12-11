"""Replay the released synthetic test against frozen historical checkpoints."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from fvgraph.dataset import load_dataset
from fvgraph.environment import Graph
from fvgraph.learning import load_policy, evaluate, summarize
from fvgraph.verify import independent_metrics
from dataclasses import replace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs/public_replay.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    episodes = [e for e in load_dataset(ROOT / "data/public_synthetic") if e.split == "test"]
    config = json.loads((ROOT / "configs/public.json").read_text(encoding="utf-8"))
    reference = json.loads((ROOT / "reports/public_reference.json").read_text(encoding="utf-8"))["metrics"]
    results = []
    trajectories = 0
    for expected in reference:
        method, seed = expected["method"], expected["seed"]
        selected = episodes
        if method == "no_graph":
            selected = [replace(e, graph=Graph(e.graph.sources, {}, {}, e.graph.retrieval, {}),
                                request=replace(e.request, seeds=())) for e in episodes]
        if method in ("feedback_value", "no_graph", "untrained_value", "no_feedback"):
            name = "no_feedback" if method == "no_feedback" else f"seed{seed}"
            policy, _ = load_policy(ROOT / "checkpoints" / name / "value.pt", untrained=method == "untrained_value")
            rows = evaluate(selected, policy, config=config)
        else:
            rows = evaluate(selected, method=method, config=config)
        for episode, row in zip(selected, rows):
            checked = independent_metrics(episode, row)
            for key, value in checked.items():
                if abs(value - row["metrics"][key]) > 1e-10:
                    raise AssertionError(f"Independent metric mismatch: {episode.request.id}/{key}")
        actual = summarize(rows)
        for key, value in actual.items():
            if abs(value - expected[key]) > 1e-9:
                raise AssertionError(f"Historical replay mismatch: {method}/{seed}/{key}: {value} vs {expected[key]}")
        results.append(dict(method=method, seed=seed, **actual))
        trajectories += len(rows)
        print(f"{method:18s} seed={str(seed):4s} feasible_NDCG={actual['feasible_ndcg']:.4f} reads={actual['reads']:.3f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(verified=True, trajectories=trajectories, results=results), indent=2), encoding="utf-8")
    print(f"Verified {trajectories} public trajectories against frozen results.")


if __name__ == "__main__":
    main()
