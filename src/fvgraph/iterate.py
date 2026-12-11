"""FV2 iteration with fresh controlled requests; FV1 results remain intact."""
import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
import torch
from .dataset import synthetic,original_cache_episodes,save_dataset,load_dataset
from .environment import Graph
from .advantage import train_advantage
from .learning import evaluate,summarize,load_policy
from .experiment import dump


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument("--epochs",type=int,default=20);p.add_argument("--seeds",type=int,nargs="+",default=[7,19,37]);p.add_argument("--reuse-data",action="store_true")
    args=p.parse_args();torch.set_num_threads(1);start=time.perf_counter()
    base=args.root/"iterations/iteration05_feedback_value";out=base/"reports";out.mkdir(parents=True,exist_ok=True)
    config=dict(max_reads=6,max_steps=18,max_lookups=8,page_size=2,read_cost=.025,lookup_cost=.008,min_reads=1,max_entity_actions=16)
    protocol=dict(version="FV-Graph-2",date="2026-12-08",epochs=args.epochs,seeds=args.seeds,environment=config,
                  target="F(s,a)=expected final recommendation return minus immediate-prefix-stop utility",
                  method="On-policy mixture policy gradient with prefix-only stop baseline + 0.75 MC feedback-value regression; STOP value exactly 0",
                  collection="Model frozen during each 6-episode batch; baseline assessed after collection, not passed into policy",
                  margins=[0.,.03,.08],selection="Validation false_fraction, feasible NDCG, recall, cost",
                  evaluation="New controlled seeds after FV1 analysis; real-cache topics 12-23 are weak diagnostic tasks, not industry holdout",
                  baselines=["dense","constraint_dense","coverage","myopic","constraint_rule","untrained_value","no_feedback","no_graph"],
                  no_feedback="Same seed7, epochs and code with quality utility=0 in training targets; nonnegative stop margins only",
                  scope="Complete executable feedback retrieval algorithm; performance, industrial semantics and novelty assessed separately")
    dump(base/"protocol.json",protocol)
    if args.reuse_data:episodes=load_dataset(base/"data")
    else:
        episodes=[];families=["bridge","conflict","duplicate","scope","units","infeasible"]
        for split,n,offset in [("train",192,720000),("validation",60,820000),("test",120,920000)]:
            episodes.extend(synthetic(offset+i,split,families[i%6]) for i in range(n))
        real=original_cache_episodes(args.root,24)
        episodes.extend(e for e in real if int(e.request.id.rsplit("-",1)[1])>=12)
        save_dataset(base/"data",episodes)
    dump(out/"input_manifest.json",dict(data={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (base/"data").glob("*.jsonl")},
        code={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in Path(__file__).parent.glob("*.py")},
        counts={f"{kind}/{split}":sum(e.split==split and (e.family=="real_author_weak")== (kind=="real") for e in episodes) for kind in ["synthetic","real"] for split in ["train","validation","test"]}))
    train=[e for e in episodes if e.split=="train"];val=[e for e in episodes if e.split=="validation"];test=[e for e in episodes if e.split=="test"]
    policies={};training={}
    for seed in args.seeds:
        policies[seed],training[str(seed)]=train_advantage(train,val,seed=seed,epochs=args.epochs,folder=out/f"seed{seed}",config=config)
    control,training["no_feedback"]=train_advantage(train,val,seed=args.seeds[0],epochs=args.epochs,folder=out/"no_feedback",config=config,feedback=False)
    dump(out/"frozen_before_test.json",dict(training=training,checkpoints={name:hashlib.sha256((out/name/"value.pt").read_bytes()).hexdigest() for name in [f"seed{s}" for s in args.seeds]+["no_feedback"]}))
    rows=[]
    for method in ["dense","constraint_dense","coverage","myopic","constraint_rule"]:
        for r in evaluate(test,method=method,config=config):r.update(method=method,seed=None);rows.append(r)
    for r in evaluate(test,control,config=config):r.update(method="no_feedback",seed=args.seeds[0]);rows.append(r)
    no_graph=[replace(e,graph=Graph(e.graph.sources,{}, {},e.graph.retrieval,{}),request=replace(e.request,seeds=())) for e in test]
    for seed,policy in policies.items():
        for r in evaluate(test,policy,config=config,record_values=True):r.update(method="feedback_value",seed=seed);rows.append(r)
        untrained,_=load_policy(out/f"seed{seed}/value.pt",untrained=True)
        for r in evaluate(test,untrained,config=config):r.update(method="untrained_value",seed=seed);rows.append(r)
        for r in evaluate(no_graph,policy,config=config):r.update(method="no_graph",seed=seed);rows.append(r)
    (out/"trajectories.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf-8")
    lookup={e.request.id:e for e in test};summary=[]
    for method in sorted({r["method"] for r in rows}):
        for seed in sorted({r["seed"] for r in rows if r["method"]==method},key=str):
            for kind in ["synthetic","real"]:
                subset=[r for r in rows if r["method"]==method and r["seed"]==seed and (lookup[r["request_id"]].family=="real_author_weak")== (kind=="real")]
                if subset:summary.append(dict(method=method,seed=seed,suite=kind,**summarize(subset)))
    dump(out/"summary.json",summary);dump(out/"training.json",training)
    dump(out/"run_status.json",dict(elapsed_seconds=time.perf_counter()-start,trajectories=len(rows),status="Independent audit pending"))
    print(json.dumps(dict(summary=summary,elapsed=time.perf_counter()-start),ensure_ascii=False),flush=True)


if __name__=="__main__":main()
