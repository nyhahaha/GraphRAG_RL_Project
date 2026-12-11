"""Freeze all validation-selected models, then audit public and fresh tests."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch
from fvgraph.dataset import load_dataset, synthetic
from fvgraph.learning import load_policy, evaluate, summarize, selection_key
from fvgraph.planning import BudgetAwarePolicy
from fvgraph.verify import independent_metrics, independent_candidates


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/rl_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/rl_v1/comparison")
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    protocol = json.loads((args.runs / "protocol.json").read_text(encoding="utf-8"))
    seeds = protocol["seeds"]
    config = json.loads((ROOT / "configs/public.json").read_text(encoding="utf-8"))
    policies, selection, frozen = {}, {}, {}
    groups = defaultdict(list)
    for algorithm in ("original", "ppo", "doubleq", "rollout", "ppo_base", "doubleq_base", "doubleq_no_feedback", "doubleq_base_no_feedback"):
        for seed in seeds if algorithm in ("original", "ppo", "doubleq", "rollout", "doubleq_base") else seeds[:1]:
            folder = args.runs / algorithm / f"seed{seed}"
            history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
            if history[-1]["epoch"] != protocol["epochs"]:
                raise ValueError(f"Incomplete training: {folder}")
            path = folder / "value.pt"
            name = f"{algorithm}_seed{seed}"
            selection[name] = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
            frozen[name] = dict(path=path.relative_to(ROOT).as_posix(), sha256=digest(path))
            policies[name], _ = load_policy(path)
            groups[algorithm].append(name)
    # Algorithm choice uses aggregate VALIDATION metrics, before any test rollout.
    validation = {}
    for algorithm in ("original", "ppo", "doubleq", "rollout", "doubleq_base"):
        validation[algorithm] = {k: float(np.mean([selection[n]["validation"][k] for n in groups[algorithm]]))
                                 for k in ("false_fraction", "feasible_ndcg", "recall", "cost")}
    selected_algorithm = max(("ppo", "doubleq", "rollout", "doubleq_base"), key=lambda a: selection_key(validation[a]))
    recommended_seed = max(seeds, key=lambda s: selection_key(selection[f"{selected_algorithm}_seed{s}"]["validation"]))
    for seed in seeds:
        name = f"historical_seed{seed}"
        path = ROOT / f"checkpoints/seed{seed}/value.pt"
        policies[name], _ = load_policy(path)
        groups["historical"].append(name)
        frozen[name] = dict(path=path.relative_to(ROOT).as_posix(), sha256=digest(path))
        name = f"previous_hybrid_seed{seed}"
        policies[name] = BudgetAwarePolicy.load(ROOT / "reports/optimized/planner.json", policies[f"historical_seed{seed}"])
        groups["previous_hybrid"].append(name)
        name = f"untrained_selected_seed{seed}"
        policies[name], _ = load_policy(args.runs / selected_algorithm / f"seed{seed}/value.pt", untrained=True)
        groups["untrained_selected"].append(name)
    policies["previous_planner"] = BudgetAwarePolicy.load(ROOT / "reports/optimized/planner.json")
    groups["previous_planner"].append("previous_planner")
    policies["constraint_rule"] = None
    groups["constraint_rule"].append("constraint_rule")
    manifest = dict(protocol=protocol, selected_algorithm=selected_algorithm, recommended_seed=recommended_seed, validation=validation,
                    checkpoints=frozen, selection=selection,
                    planner_sha256=digest(ROOT / "reports/optimized/planner.json"),
                    dataset={p: digest(ROOT / "data/public_synthetic" / p) for p in ("public.jsonl", "private.jsonl")},
                    source={p.relative_to(ROOT).as_posix(): digest(p) for p in (ROOT / "src/fvgraph").glob("*.py")})
    frozen_path = args.output / "frozen_manifest.json"
    if frozen_path.exists() and json.loads(frozen_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing frozen experiment changed; choose a new output directory")
    frozen_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Frozen validation-selected algorithm:", selected_algorithm, flush=True)
    public = [e for e in load_dataset(ROOT / "data/public_synthetic") if e.split == "test"]
    fresh = protocol["fresh_test"]
    families = fresh["families"]
    episodes_by_split = {"public_test": public,
                         "fresh_test": [synthetic(fresh["offset"] + i, "test", families[i % len(families)]) for i in range(fresh["count"])]}
    report = dict(selected_algorithm=selected_algorithm, recommended_seed=recommended_seed, validation=validation, groups=dict(groups), splits={}, audited_trajectories=0)
    for split, episodes in episodes_by_split.items():
        methods, all_rows = {}, {}
        for name, policy in policies.items():
            started = time.perf_counter()
            rows = evaluate(episodes, policy, method="constraint_rule" if policy is None else None, config=config)
            elapsed = time.perf_counter() - started
            for ep, row in zip(episodes, rows):
                checked = independent_metrics(ep, row)
                assert all(abs(v - row["metrics"][k]) < 1e-10 for k, v in checked.items())
                read = row["trace"][-1]["read_sources"]
                assert row["recommendation"] == independent_candidates(ep, read)[:ep.request.k]
                assert len(read) == row["reads"] <= config["max_reads"]
                assert row["steps"] <= config["max_steps"] and row["lookups"] <= config["max_lookups"]
                assert len([s for s in row["trace"] if s["action"].startswith("READ:")]) == len(read)
            by_family = defaultdict(list)
            for ep, row in zip(episodes, rows): by_family[ep.family].append(row)
            methods[name] = dict(metrics=summarize(rows), seconds=elapsed,
                                 families={f: summarize(rr) for f, rr in by_family.items()})
            all_rows[name] = rows
            with gzip.open(args.output / f"{split}_{name}.jsonl.gz", "wt", encoding="utf-8") as handle:
                for row in rows: handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            report["audited_trajectories"] += len(rows)
            print(split, name, "ndcg", round(methods[name]["metrics"]["feasible_ndcg"], 5), "reads", round(methods[name]["metrics"]["reads"], 3), flush=True)
        aggregates = {}
        for group, names in groups.items():
            fields = methods[names[0]]["metrics"]
            aggregates[group] = {k: dict(mean=float(np.mean([methods[n]["metrics"][k] for n in names])),
                                         std=float(np.std([methods[n]["metrics"][k] for n in names], ddof=1)) if len(names) > 1 else 0.) for k in fields}
        paired = {}
        feasible = np.asarray([e.judge(dict(recommendation=[], cost=0.))["feasible"] > 0 for e in episodes])
        def metric_vector(group, metric):
            return np.mean([[r["metrics"][metric] if metric == "ndcg" else r[metric] for r in all_rows[n]] for n in groups[group]], axis=0)
        for baseline in ("original", "previous_hybrid", "historical"):
            for metric in ("ndcg", "reads", "cost"):
                delta = metric_vector(selected_algorithm, metric) - metric_vector(baseline, metric)
                if metric == "ndcg": delta = delta[feasible]
                rng = np.random.default_rng(20261211)
                means = np.mean(delta[rng.integers(0, len(delta), size=(2000, len(delta)))], axis=1)
                paired[f"{metric}_vs_{baseline}"] = dict(mean=float(delta.mean()),
                    ci95=[float(v) for v in np.quantile(means, [.025, .975])],
                    improved=int(np.sum(delta > 1e-10)) if metric == "ndcg" else int(np.sum(delta < -1e-10)),
                    worsened=int(np.sum(delta < -1e-10)) if metric == "ndcg" else int(np.sum(delta > 1e-10)))
        report["splits"][split] = dict(methods=methods, aggregates=aggregates, paired=paired)
        (args.output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Verify weights have not changed during evaluation.
    for row in frozen.values(): assert digest(ROOT / row["path"]) == row["sha256"]
    print("Audited", report["audited_trajectories"], "trajectories", flush=True)


if __name__ == "__main__": main()
