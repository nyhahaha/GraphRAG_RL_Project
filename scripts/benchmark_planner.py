"""Fit on train, freeze before validation/test, audit paired outcomes."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from fvgraph.dataset import load_dataset
from fvgraph.learning import load_policy, evaluate, summarize
from fvgraph.planning import BudgetAwarePolicy
from fvgraph.verify import independent_metrics, independent_candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs/planner")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    data = load_dataset(ROOT / "data/public_synthetic")
    config = json.loads((ROOT / "configs/public.json").read_text(encoding="utf-8"))
    planner = BudgetAwarePolicy.fit([e for e in data if e.split == "train"])
    planner.save(args.output / "planner.json")  # freeze before either holdout
    policies = {"constraint_rule": None, "planner": planner}
    for seed in (7, 19, 37):
        policy, _ = load_policy(ROOT / f"checkpoints/seed{seed}/value.pt")
        policies[f"fv_seed{seed}"] = policy
        policies[f"hybrid_seed{seed}"] = BudgetAwarePolicy.load(args.output / "planner.json", policy)
    report = {"scope": "public synthetic only; training-annotation priors; no retraining of FV",
              "config": config, "pass_rates": planner.pass_rates, "splits": {}}
    for split in ("validation", "test"):
        episodes = [e for e in data if e.split == split]
        result = {}; rows_by_method = {}
        for name, policy in policies.items():
            start = time.perf_counter()
            rows = evaluate(episodes, policy, method="constraint_rule" if policy is None else None, config=config)
            elapsed = time.perf_counter() - start
            for ep, row in zip(episodes, rows):
                for key, value in independent_metrics(ep, row).items():
                    assert abs(value - row["metrics"][key]) < 1e-10
                loaded = row["trace"][-1]["read_sources"]
                assert row["recommendation"] == independent_candidates(ep, loaded)[:ep.request.k]
                assert len(loaded) == row["reads"] <= config["max_reads"]
                assert row["steps"] <= config["max_steps"]
                assert row["lookups"] <= config["max_lookups"]
            families = defaultdict(list)
            for ep, row in zip(episodes, rows):
                families[ep.family].append(row)
            result[name] = dict(metrics=summarize(rows), seconds=elapsed,
                                families={f: summarize(rr) for f, rr in families.items()})
            rows_by_method[name] = rows
            print(split, name, result[name]["metrics"]["feasible_ndcg"], result[name]["metrics"]["reads"], flush=True)
        base = rows_by_method["fv_seed19"]
        new = rows_by_method["hybrid_seed19"]
        result["paired_vs_seed19"] = {
            "ndcg_improved": sum(n["metrics"]["ndcg"] > b["metrics"]["ndcg"] + 1e-10 for b, n in zip(base, new)),
            "ndcg_worsened": sum(n["metrics"]["ndcg"] < b["metrics"]["ndcg"] - 1e-10 for b, n in zip(base, new)),
            "episodes": len(episodes)}
        report["splits"][split] = result
        (args.output / f"{split}_trajectories.json").write_text(json.dumps(rows_by_method, ensure_ascii=False), encoding="utf-8")
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
