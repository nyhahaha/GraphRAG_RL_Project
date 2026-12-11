"""Independent outcome/provenance audit and frozen-checkpoint replay."""
import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from .dataset import load_dataset
from .environment import Graph
from .learning import load_policy,rollout
from .experiment import dump


def independent_status(condition,fact,packet):
    quote=packet.text[fact.start:fact.end]
    assert 0<=fact.start<fact.end<=len(packet.text)
    if condition.context!=fact.context:return "out_of_scope"
    if condition.kind=="pattern":
        assert quote==str(fact.value) and re.search(condition.target,quote,re.I)
        return "support"
    if condition.kind=="category":
        assert str(fact.value).lower() in quote.lower()
        return "support" if str(fact.value).casefold()==str(condition.target).casefold() else "conflict"
    # Separate conversion implementation, not imported from the evidence engine.
    conv={"C":lambda x:x,"K":lambda x:x-273.15,"Pa":lambda x:x,
          "MPa":lambda x:x*1000000,"GPa":lambda x:x*1000000000,
          "mm":lambda x:x/1000,"um":lambda x:x/1000000,"nm":lambda x:x/1000000000,
          "s":lambda x:x,"ms":lambda x:x/1000,"per_hour":lambda x:x}
    nums=[float(s) for s in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?",quote)]
    assert any(abs(n-float(fact.value))<1e-8 for n in nums) and fact.unit in quote
    a,b=conv[fact.unit](float(fact.value)),conv[condition.unit](float(condition.target))
    passed=a<=b+1e-8 if condition.op=="le" else a>=b-1e-8 if condition.op=="ge" else abs(a-b)<1e-8
    return "support" if passed else "conflict"


def independent_candidates(ep,loaded):
    conditions={c.key:c for c in ep.request.conditions};support=defaultdict(set);conflict=defaultdict(set);groups=defaultdict(set)
    for sid in loaded:
        source=ep.graph.sources[sid];packet=ep.packets[sid]
        assert packet.source_id==sid
        for fact in packet.facts:
            assert fact.candidate in source.candidates
            state=independent_status(conditions[fact.key],fact,packet)
            if state=="support":support[fact.candidate,fact.key].add(source.group);groups[fact.candidate].add(source.group)
            elif state=="conflict":conflict[fact.candidate,fact.key].add(source.group)
    complete=[]
    for candidate in ep.request.candidates:
        if all(support[candidate,c.key] and not conflict[candidate,c.key] for c in ep.request.conditions if c.hard) and len(groups[candidate])>=ep.request.min_groups:
            complete.append(candidate)
    return sorted(complete,key=lambda c:(-ep.request.candidates[c],c))


def independent_metrics(ep,row):
    feasible=independent_candidates(ep,ep.packets)
    grades={c:(3 if ep.family=="real_author_weak" or ep.request.candidates[c]>=.9 else 2) if c in feasible else 0 for c in ep.request.candidates}
    assert grades==ep.grades
    ranked=row["recommendation"];ideal=sorted(grades.values(),reverse=True)[:ep.request.k]
    denominator=sum((2**v-1)/math.log2(i+2) for i,v in enumerate(ideal))
    numerator=sum((2**grades[c]-1)/math.log2(i+2) for i,c in enumerate(ranked))
    ndcg=numerator/denominator if denominator else float(not ranked)
    hits=len(set(ranked)&set(feasible));bad=len(set(ranked)-set(feasible))
    recall=hits/min(len(feasible),ep.request.k) if feasible else float(not ranked)
    false=bad/max(1,len(ranked));utility=2*ndcg+.5*recall-3*false
    return dict(ndcg=ndcg,recall=recall,false_fraction=false,utility=utility,reward=utility-row["cost"])


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--stage",default="iteration05_feedback_value");args=parser.parse_args();torch.set_num_threads(1)
    base=args.root/"iterations"/args.stage;out=base/"reports"
    episodes=load_dataset(base/"data");lookup={e.request.id:e for e in episodes}
    rows=[json.loads(l) for l in (out/"trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
    protocol=json.loads((base/"protocol.json").read_text(encoding="utf-8"));config=protocol["environment"]
    errors=[];replayed=0;checked_reads=checked_facts=0;max_metric_error=0.;policies={};grouped=defaultdict(list)
    rawtrees={};cases=[];bridge_count=0;bound_original_reads=0
    for e in episodes:
        # Assert private truth agrees with an independently reconstructed ledger.
        independent_metrics(e,dict(recommendation=[],cost=0.))
    for row in rows:
        ep=lookup[row["request_id"]]
        try:
            seen=set();reads=0;lookups=0;chars=0
            for trace in row["trace"]:
                action=trace["action"]
                if action.startswith("READ:"):
                    sid=action[5:];assert sid not in seen;seen.add(sid);reads+=1
                    packet=ep.packets[sid];chars+=len(packet.text);checked_facts+=len(packet.facts);checked_reads+=1
                    if ep.family=="real_author_weak":
                        cacheid=ep.request.id.split("-")[1]
                        if cacheid not in rawtrees:rawtrees[cacheid]=json.loads((args.root/"data/real_graphs"/cacheid/"tree.json").read_text(encoding="utf-8"))
                        raw=rawtrees[cacheid][sid]["text"]
                        assert raw.split("Abstract:",1)[1].strip()==packet.text
                        author_line=re.search(r"^Authors:\s*(.+)$",raw,re.M).group(1)
                        assert all(f.candidate in [s.strip() for s in author_line.split(",")] for f in packet.facts)
                        topic=re.search(r"scholar with ([a-z]+):",ep.request.query).group(1)
                        if packet.facts:assert re.search(r"\b"+re.escape(topic)+r"\b",packet.text,re.I)
                        bound_original_reads+=1
                elif action.startswith(("EXPAND:","SEARCH:")):lookups+=1
                expected=independent_candidates(ep,seen)[:ep.request.k]
                assert expected==trace["recommendation_after"]
            assert reads==row["reads"]<=config["max_reads"]
            assert lookups==row["lookups"]<=config["max_lookups"] and chars==row["chars"]
            assert len(row["trace"])==row["steps"]<=config["max_steps"]
            assert abs(row["cost"]-(reads*config["read_cost"]+lookups*config["lookup_cost"]))<1e-10
            metrics=independent_metrics(ep,row)
            for k,v in metrics.items():max_metric_error=max(max_metric_error,abs(v-row["metrics"][k]))
            seed=row["seed"];method=row["method"]
            replay_episode=ep
            if method=="no_graph":replay_episode=replace(ep,graph=Graph(ep.graph.sources,{}, {},ep.graph.retrieval,{}),request=replace(ep.request,seeds=()))
            if method in ("feedback_value","untrained_value","no_graph","no_feedback"):
                key=(method,seed)
                if key not in policies:
                    path=out/("no_feedback" if method=="no_feedback" else f"seed{seed}")/"value.pt"
                    policies[key]=load_policy(path,untrained=method=="untrained_value")[0]
                replay,_=rollout(replay_episode,policies[key],config=config)
            else:replay,_=rollout(ep,method=method,config=config)
            assert replay["trace"]==row["trace"] and replay["recommendation"]==row["recommendation"]
            replayed+=1
            if method=="feedback_value" and ep.family=="bridge" and row["metrics"]["hits"]:
                positive=[v for v in row["value_trace"] if v["action"].startswith("EXPAND:bridge:") and v["feedback_value"] is not None and v["feedback_value"]>0]
                if positive:
                    bridge_count+=1
                    if len(cases)<4:cases.append(dict(request_id=ep.request.id,seed=seed,kind="delayed_bridge",value=positive,trace=row["trace"],metrics=row["metrics"]))
            if method=="feedback_value" and ep.family=="real_author_weak" and row["recommendation"] and len(cases)<10:
                cases.append(dict(request_id=ep.request.id,seed=seed,kind="original_author_witness",recommendation=row["recommendation"],evidence=row["evidence"],metrics=row["metrics"]))
            suite="real" if ep.family=="real_author_weak" else "synthetic"
            grouped[(method,seed,suite)].append(row)
        except Exception as exc:errors.append(dict(request_id=row["request_id"],method=row["method"],seed=row["seed"],error=str(exc)))
    # Recompute every saved aggregate from independently checked rows.
    summary=json.loads((out/"summary.json").read_text(encoding="utf-8"));groups_checked=0
    for metric in summary:
        group=grouped[metric["method"],metric["seed"],metric["suite"]]
        feasible=[r for r in group if r["metrics"]["feasible"]]
        value=np.mean([r["metrics"]["ndcg"] for r in feasible]) if feasible else 0.
        if abs(value-metric["feasible_ndcg"])>1e-12:errors.append(dict(aggregate=metric))
        groups_checked+=1
    feedback_targets=0
    for p in out.glob("*/feedback_samples.json"):
        for episode in json.loads(p.read_text(encoding="utf-8")):
            for step in episode["action_feedback"]:
                assert abs(step["target"]-(episode["final_utility"]-step["remaining_cost"]-step["stop_feedback"]))<1e-9
                if step["action"]=="STOP":assert abs(step["target"])<1e-9
                feedback_targets+=1
    frozen=json.loads((out/"frozen_before_test.json").read_text(encoding="utf-8"))
    checkpoint_changes=[]
    for name,h in frozen["checkpoints"].items():
        folder=name if name.startswith("seed") or name=="no_feedback" else "seed"+name
        if hashlib.sha256((out/folder/"value.pt").read_bytes()).hexdigest()!=h:checkpoint_changes.append(folder)
    protected=json.loads((args.root/"iterations/iteration04_fvgraph/reports/protected_hashes.json").read_text(encoding="utf-8"))
    old_changes=[p for p,h in protected.items() if hashlib.sha256((args.root/p).read_bytes()).hexdigest()!=h]
    report=dict(trajectory_replays=replayed,total_trajectories=len(rows),source_reads_checked=checked_reads,
                source_facts_checked=checked_facts,original_abstract_author_reads_checked=bound_original_reads,
                aggregate_groups_checked=groups_checked,max_independent_metric_error=max_metric_error,
                training_feedback_targets_checked=feedback_targets,positive_delayed_bridge_runs=bridge_count,
                checkpoint_hash_changes=checkpoint_changes,protected_file_changes=old_changes,errors=errors,
                scope="Independent software/rubric audit; no expert semantic or industry guarantee")
    dump(out/"verification.json",report);dump(out/"source_cases.json",cases)
    # Conditional paired uncertainty, not a cross-industry significance claim.
    strong={r["request_id"]:r["metrics"]["ndcg"] for r in rows if r["method"]=="constraint_rule" and lookup[r["request_id"]].family!="real_author_weak" and r["metrics"]["feasible"]}
    values=defaultdict(list)
    for r in rows:
        if r["method"]=="feedback_value" and r["request_id"] in strong:values[r["request_id"]].append(r["metrics"]["ndcg"])
    delta=np.array([np.mean(values[q])-base for q,base in strong.items()]);rng=np.random.default_rng(20261208)
    samples=rng.choice(delta,(5000,len(delta)),replace=True).mean(1)
    dump(out/"paired_analysis.json",dict(comparator="constraint_rule",scope="synthetic feasible requests, mean over 3 fixed seeds; conditional exploratory bootstrap",queries=len(delta),mean_difference=float(delta.mean()),ci95=np.quantile(samples,[.025,.975]).tolist()))
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if errors or old_changes or checkpoint_changes or max_metric_error>1e-9:raise SystemExit(1)


if __name__=="__main__":main()
