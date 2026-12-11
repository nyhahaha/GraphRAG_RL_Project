"""Reproducible end-to-end feedback-value experiment, no remote writes."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from .dataset import build_synthetic, original_cache_episodes, save_dataset
from .learning import train_value,evaluate,summarize,load_policy,FeedbackPolicy
from .environment import Graph
from dataclasses import replace


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--epochs",type=int,default=10)
    parser.add_argument("--seeds",nargs="+",type=int,default=[7,19,37])
    parser.add_argument("--build-only",action="store_true")
    args=parser.parse_args();torch.set_num_threads(1);start=time.perf_counter()
    base=args.root/"iterations/iteration04_fvgraph";out=base/"reports";out.mkdir(parents=True,exist_ok=True)
    config=dict(max_reads=6,max_steps=18,max_lookups=8,page_size=2,read_cost=.025,lookup_cost=.008,min_reads=1,max_entity_actions=16)
    protocol=dict(version="FV-Graph-1",date="2026-12-08",objective="Terminal recommendation feedback learns stop-relative multi-step graph-action value",
        algorithm="Double DQN gamma=1; 0.25 factual Monte Carlo auxiliary; frozen target every 80 updates",
        seeds=args.seeds,epochs=args.epochs,environment=config,
        datasets=dict(synthetic="144 train / 48 validation / 96 test; six controlled multi-source families; independent episode seeds",
                      real="Original cache author bindings and abstract patterns; 36/12/24 requests; previously used caches, weak semantic labels"),
        selection="Validation-only lexicographic false_fraction, feasible NDCG, recall, cost; stop margins -0.15,0,0.15",
        baselines=["dense","constraint_dense","coverage","myopic","constraint_rule","untrained_value"],
        ablations=["no_graph","no_feedback"],
        completion_gates=["typed cross-source evidence","actual multi-step terminal-feedback updates","three seeds and checkpoint replay",
                          "original Retriever hook inference without judge","independent metrics and provenance audit","formal algorithm and reproducible artifacts"],
        claims="No promised superiority, no industrial expert validation, no novelty/optimality/probability-safety claim")
    dump(base/"protocol.json",protocol)
    oldpaths=list((args.root/"src/techmatch_graphrl_v2").glob("*.py"))+list((args.root/"src/techmatch_graphrl_a").glob("*.py"))+list((args.root/"iterations/iteration03a/reports").glob("*.json"))+list((args.root/"data/real_graphs").glob("*/*.json"))
    hashes={str(p.relative_to(args.root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in oldpaths}
    dump(out/"protected_hashes.json",hashes)
    episodes=build_synthetic();real=original_cache_episodes(args.root);episodes+=real
    save_dataset(base/"data",episodes)
    dataset_counts={f"{suite}/{split}":sum(e.split==split and (e.family=="real_author_weak")== (suite=="real") for e in episodes)
                    for suite in ["synthetic","real"] for split in ["train","validation","test"]}
    dump(out/"dataset_manifest.json",dict(counts=dataset_counts,
        source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (base/"data").glob("*.jsonl")},
        grade_distribution={f"{suite}/{split}":dict(episodes=sum(e.split==split and (e.family=="real_author_weak")== (suite=="real") for e in episodes),
            feasible=sum(e.split==split and (e.family=="real_author_weak")== (suite=="real") and any(e.grades.values()) for e in episodes)) for suite in ["synthetic","real"] for split in ["train","validation","test"]}))
    print(json.dumps(dict(dataset_counts=dataset_counts),ensure_ascii=False),flush=True)
    if args.build_only:return
    train=[e for e in episodes if e.split=="train"];val=[e for e in episodes if e.split=="validation"];test=[e for e in episodes if e.split=="test"]
    policies={};training={}
    for seed in args.seeds:
        policy,record=train_value(train,val,seed=seed,epochs=args.epochs,folder=out/f"seed{seed}",config=config)
        policies[seed]=policy;training[str(seed)]=record
    no_feedback,control=train_value(train,val,seed=args.seeds[0],epochs=args.epochs,
                                    folder=out/"no_feedback",config=config,feedback=False)
    training["no_feedback"]=control
    # All checkpoints and stopping margins are now frozen. No earlier code in
    # this run evaluates test outcomes for parameter/epoch selection.
    frozen={str(seed):hashlib.sha256((out/f"seed{seed}/value.pt").read_bytes()).hexdigest() for seed in args.seeds}
    dump(out/"frozen_before_test.json",dict(checkpoints=frozen,training=training))
    rows=[]
    for method in protocol["baselines"][:-1]:
        for r in evaluate(test,method=method,config=config):r.update(method=method,seed=None);rows.append(r)
    for r in evaluate(test,no_feedback,config=config):r.update(method="no_feedback",seed=args.seeds[0]);rows.append(r)
    for seed,policy in policies.items():
        for r in evaluate(test,policy,config=config,record_values=True):r.update(method="feedback_value",seed=seed);rows.append(r)
        untrained,_=load_policy(out/f"seed{seed}/value.pt",untrained=True)
        for r in evaluate(test,untrained,config=config):r.update(method="untrained_value",seed=seed);rows.append(r)
        no_graph=[replace(e,graph=Graph(e.graph.sources,{}, {},e.graph.retrieval,{}),request=replace(e.request,seeds=())) for e in test]
        for r in evaluate(no_graph,policy,config=config):r.update(method="no_graph",seed=seed);rows.append(r)
    (out/"trajectories.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf-8")
    lookup={e.request.id:e for e in test};summary=[]
    for method in sorted({r["method"] for r in rows}):
        for seed in sorted({r["seed"] for r in rows if r["method"]==method},key=str):
            for suite in ["synthetic","real"]:
                subset=[r for r in rows if r["method"]==method and r["seed"]==seed and (lookup[r["request_id"]].family=="real_author_weak")== (suite=="real")]
                if subset:summary.append(dict(method=method,seed=seed,suite=suite,**summarize(subset)))
    dump(out/"summary.json",summary)
    dump(out/"training.json",training)
    changes=[str(p) for p in oldpaths if hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p.relative_to(args.root))]]
    dump(out/"run_status.json",dict(elapsed_seconds=time.perf_counter()-start,trajectories=len(rows),protected_file_changes=changes,
                                   status="Training and first evaluation complete; independent verification pending"))
    print(json.dumps(dict(training=training,summary=summary,elapsed=time.perf_counter()-start),ensure_ascii=False),flush=True)


if __name__=="__main__":main()
