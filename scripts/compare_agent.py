"""Freeze raw-agent variants on validation, then test with query controls."""
import argparse
from dataclasses import replace,asdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from fvgraph.dataset import load_dataset,synthetic
from fvgraph.agent_data import vary_goals,template_schedule
from fvgraph.agent_data import environment_for,raw_request
from fvgraph.agent_eval import judge_raw
from fvgraph.agent_train import load_agent,summarize,key,evaluate_agent,save_ensemble,collect
from fvgraph.agent_model import EnsembleRawAgent,pack,run_batch
from fvgraph.learning import load_policy,evaluate as old_evaluate,summarize as old_summarize
from fvgraph.planning import BudgetAwarePolicy


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def export_demo(ep,path):
    path.mkdir(parents=True,exist_ok=True);store=path/'sources';store.mkdir(exist_ok=True)
    g=ep.graph;r=raw_request(ep,6)
    public=dict(sources={s:asdict(v) for s,v in g.sources.items()},postings=g.postings,neighbors=g.neighbors,
                retrieval=g.retrieval,source_entities=g.source_entities,candidates=r.candidates,seeds=r.seeds,
                query_keys=r.query_keys,k=r.k)
    (path/'index.json').write_text(json.dumps(public,ensure_ascii=False,indent=2),encoding='utf-8')
    (path/'query.txt').write_text(r.query,encoding='utf-8')
    for sid,p in ep.packets.items():
        (store/(sid+'.json')).write_text(json.dumps(dict(source_id=sid,text=p.text),ensure_ascii=False),encoding='utf-8')


def audit_gradient(path,train,config):
    import random
    agent,saved=load_agent(path);records=[]
    for ep in train[:8]:
        replay,_=collect(ep,agent,random.Random(77),1.,config,n_step=1)
        records.extend(replay)
        if len(records)>=16:break
    batch=records[:16];data=pack([r['record']['obs'] for r in batch])
    values=agent.model(data)[0][torch.arange(len(batch)),torch.tensor([r['index'] for r in batch])]
    y=torch.tensor([r['reward'] for r in batch],dtype=torch.float32)
    active=[(i,r['nxt']) for i,r in enumerate(batch) if not r['done']]
    with torch.no_grad():
        if active:
            q=agent.model(pack([o for _,o in active]))[0].max(1).values
            for (i,_),v in zip(active,q):y[i]+=v
    loss=torch.nn.functional.smooth_l1_loss(values,y)
    parameters=[agent.model.text.embedding.weight,agent.model.value_proj[0].weight,agent.model.advantage[0].weight,agent.model.source_head.weight]
    grads=torch.autograd.grad(loss,parameters,allow_unused=True)
    norms={k:float(g.norm()) if g is not None else 0. for k,g in zip(('text','graph','q','semantic_evidence'),grads)}
    state=saved['state_dict'];pre=saved['pretrained_state']
    deltas={name:float(torch.sqrt(sum(((state[k]-pre[k])**2).sum() for k in state if k.startswith(prefix))))
            for name,prefix in [('text',('text.',)),('graph',('query_proj.','key_proj.','value_proj.','norm.','fusion.','evidence_projection.')),('q',('advantage.','value.'))]}
    return dict(pure_td_gradient_norms=norms,rl_parameter_changes=deltas,selected_epoch=saved['selected_epoch'])


def fixed_pair_rollout(env,agent):
    """Strong equal-input control: fixed public candidate/source plan,
    followed by the SAME trained neural terminal decision. No fact labels.
    """
    from fvgraph.agent_model import observe
    plan=[]
    for c in sorted(env.request.candidates,key=lambda c:(-env.request.candidates[c],c)):
        ids=sorted((s for s,v in env.graph.sources.items() if c in v.candidates),
                   key=lambda s:(-env.graph.sources[s].relevance,s))[:2]
        plan.extend(s for s in ids if s not in plan)
    while not env.done:
        legal=env.actions();unread=[s for s in plan if s not in env.texts]
        if env.reads<env.max_reads and unread:
            target=unread[0]
            if 'READ:'+target in legal:env.step('READ:'+target);continue
            nav=[a for a in legal if a.startswith(('SEARCH:','EXPAND:'))]
            direct=[a for a in nav if target in env.preview(a)]
            if direct:env.step(direct[0]);continue
            search=next((a for a in nav if a=='SEARCH:'+env.request.query_keys[0]),None)
            if search or nav:env.step(search or nav[0]);continue
        obs=observe(env,agent.tokenizer);data=pack([obs])
        models=[a.model for a in agent.agents] if isinstance(agent,EnsembleRawAgent) else [agent.model]
        with torch.no_grad():values=torch.stack([m(data)[0][0] for m in models]).mean(0)
        terminal=[i for i,a in enumerate(obs['actions']) if a=='ANSWER' or a.startswith('SUBMIT:')]
        if not terminal:
            env.step(next(a for a in legal if a.startswith('READ:')));continue
        j=max(terminal,key=lambda i:(float(values[i]),-i))
        action='ANSWER' if 'ANSWER' in legal and values[j]<=agent.margin else obs['actions'][j]
        env.step(action)
    return env.result()


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.runs=args.runs.resolve();args.output=args.output.resolve()
    torch.set_num_threads(1);args.output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((args.runs/'protocol.json').read_text(encoding='utf-8'))
    config=json.loads((ROOT/'configs/public.json').read_text(encoding='utf-8'))
    agents={};selections={};frozen={};groups={}
    for variant in ('attention','pooling'):
        groups[variant]=[]
        for seed in protocol['seeds']:
            folder=args.runs/variant/f'seed{seed}'
            h=json.loads((folder/'history.json').read_text(encoding='utf-8'))
            if h[-1]['epoch']!=protocol['epochs']:raise ValueError('Incomplete training: '+str(folder))
            path=folder/'agent.pt';name=f'{variant}_seed{seed}'
            agents[name],_=load_agent(path)
            selections[name]=json.loads((folder/'selection.json').read_text(encoding='utf-8'))
            frozen[name]=dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path))
            groups[variant].append(name)
    data=load_dataset(ROOT/'data/public_synthetic')
    train=vary_goals([e for e in data if e.split=='train'])
    validation=vary_goals([e for e in data if e.split=='validation'],holdout=True)
    # Recheck saved candidates with prompt style counterbalanced across goals.
    # The training-time curve used one heldout template per goal; no test data
    # is used for this final selection or margin calibration.
    for name,agent in agents.items():
        selections[name]['original_validation']=selections[name]['validation']
        selections[name]['validation']=summarize(evaluate_agent(validation,agent,config,balanced=True))
    val={v:{m:float(np.mean([selections[n]['validation'][m] for n in ns])) for m in
            ('reward','feasible_ndcg','recall','false_fraction','cost')} for v,ns in groups.items()}
    chosen=max(val,key=lambda v:key(val[v]))
    seed=max(protocol['seeds'],key=lambda s:key(selections[f'{chosen}_seed{s}']['validation']))
    control=ROOT/protocol['mc_mixture_control'];control_path=control/'agent.pt'
    if json.loads((control/'history.json').read_text(encoding='utf-8'))[-1]['epoch']!=protocol['epochs']:raise ValueError('Incomplete MC control')
    agents['mc_control_seed7'],_=load_agent(control_path);groups['mc_control']=['mc_control_seed7']
    selections['mc_control_seed7']=json.loads((control/'selection.json').read_text(encoding='utf-8'))
    selections['mc_control_seed7']['original_validation']=selections['mc_control_seed7']['validation']
    selections['mc_control_seed7']['validation']=summarize(evaluate_agent(validation,agents['mc_control_seed7'],config,balanced=True))
    frozen['mc_control_seed7']=dict(path=control_path.relative_to(ROOT).as_posix(),sha256=digest(control_path))
    ensembles=[]
    for margin in (0.,.08,.2):
        e=EnsembleRawAgent([agents[n] for n in groups[chosen]],margin)
        metric=summarize(evaluate_agent(validation,e,config,balanced=True));ensembles.append((key(metric),margin,metric,e))
    _,ensemble_margin,ensemble_metric,ensemble=max(ensembles,key=lambda x:(x[0],-x[1]))
    agents['selected_ensemble']=ensemble;groups['ensemble']=['selected_ensemble']
    deployment='ensemble' if key(ensemble_metric)>key(selections[f'{chosen}_seed{seed}']['validation']) else f'{chosen}_seed{seed}'
    deployment_metric=ensemble_metric if deployment=='ensemble' else selections[deployment]['validation']
    if key(selections['mc_control_seed7']['validation'])>key(deployment_metric):deployment='mc_control_seed7'
    if protocol.get('refinement'):
        folder=ROOT/protocol['refinement'];path=folder/'agent.pt'
        if json.loads((folder/'history.json').read_text(encoding='utf-8'))[-1]['epoch']!=protocol['refinement_epochs']:raise ValueError('Incomplete refinement')
        name='semantic_refinement';agents[name],_=load_agent(path);groups['refinement']=[name]
        selections[name]=json.loads((folder/'selection.json').read_text(encoding='utf-8'))
        selections[name]['original_validation']=selections[name]['validation']
        selections[name]['validation']=summarize(evaluate_agent(validation,agents[name],config,balanced=True))
        frozen[name]=dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path))
        deployment_metric=ensemble_metric if deployment=='ensemble' else selections[deployment]['validation']
        if key(selections[name]['validation'])>key(deployment_metric):deployment=name
    save_ensemble([args.runs/chosen/f'seed{s}/agent.pt' for s in protocol['seeds']],args.output/'ensemble.pt',ensemble_margin,config)
    audit={n:audit_gradient(ROOT/m['path'],train,config) for n,m in frozen.items()}
    (args.output/'gradient_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    groups['pretrained_only']=[];groups['shuffled_query']=[];groups['fixed_pairs_same_reader']=[]
    for s in protocol['seeds']:
        name=f'pretrained_seed{s}';agents[name],_=load_agent(args.runs/chosen/f'seed{s}/agent.pt',pretrained=True)
        groups['pretrained_only'].append(name)
        name=f'shuffled_query_seed{s}';agents[name]=agents[f'{chosen}_seed{s}'];groups['shuffled_query'].append(name)
        name=f'fixed_pairs_seed{s}';agents[name]=agents[f'{chosen}_seed{s}'];groups['fixed_pairs_same_reader'].append(name)
    manifest=dict(protocol=protocol,chosen=chosen,seed=seed,deployment=deployment,validation=val,ensemble_validation=ensemble_metric,
                  ensemble_margin=ensemble_margin,selection=selections,models=frozen,
                  sources={q.relative_to(ROOT).as_posix():digest(q) for q in (ROOT/'src/fvgraph').glob('*.py')})
    frozen_path=args.output/'frozen_manifest.json'
    if frozen_path.exists() and json.loads(frozen_path.read_text(encoding='utf-8'))!=manifest:raise ValueError('Frozen experiment changed')
    frozen_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Frozen',chosen,'seed',seed,flush=True)
    parents=[e for e in data if e.split=='test']
    fresh=[synthetic(protocol['fresh_parent_offset']+i,'test',('bridge','conflict','duplicate','scope','units','infeasible')[i%6])
           for i in range(protocol['fresh_parent_count'])]
    tests={'original_goal':parents,'varied_goal':vary_goals(parents,holdout=True),'fresh_varied_goal':vary_goals(fresh,holdout=True)}
    report=dict(chosen=chosen,seed=seed,deployment=deployment,validation=val,ensemble_validation=ensemble_metric,
                groups=groups,splits={},audited_trajectories=0,
                scope='End-to-end raw-query/raw-source bounded recommendation, not free-form LLM QA')
    for split,episodes in tests.items():
        methods={};all_rows={}
        schedule=template_schedule(episodes)
        for name,agent in agents.items():
            rows=[];started=time.perf_counter()
            environments=[]
            for i,ep in enumerate(episodes):
                template=schedule[i]
                env=environment_for(ep,config,template)
                if name.startswith('shuffled_query'):
                    if split=='original_goal':
                        other=vary_goals([ep],holdout=True)[2]
                    else:other=episodes[(i//3)*3+(i+1)%3]
                    env.request=replace(env.request,query=raw_request(other,template).query)
                environments.append(env)
            results=[fixed_pair_rollout(env,agent) for env in environments] if name.startswith('fixed_pairs') else run_batch(agent,environments)
            for ep,row in zip(episodes,results):
                row['request_id']=ep.request.id;row['metrics']=judge_raw(ep,row)
                assert row['reads']==len(row['read_sources'])<=config['max_reads']
                assert row['steps']<=config['max_steps'] and row['lookups']<=config['max_lookups']
                assert sum(t['action'].startswith('READ:') for t in row['trace'])==row['reads']
                assert len(set(row['recommendation']))==len(row['recommendation'])<=ep.request.k
                for c,cites in row['citations'].items():
                    for cite in cites:
                        assert cite['source_id'] in row['read_sources']
                        assert cite['text']==ep.packets[cite['source_id']].text
                        assert c in ep.graph.sources[cite['source_id']].candidates
                rows.append(row)
            methods[name]=dict(metrics=summarize(rows),seconds=time.perf_counter()-started)
            all_rows[name]=rows;report['audited_trajectories']+=len(rows)
            with gzip.open(args.output/f'{split}_{name}.jsonl.gz','wt',encoding='utf-8') as h:
                for row in rows:h.write(json.dumps(row,ensure_ascii=False)+'\n')
            print(split,name,methods[name]['metrics'],flush=True)
        aggregates={v:{m:dict(mean=float(np.mean([methods[n]['metrics'][m] for n in ns])),
                               std=float(np.std([methods[n]['metrics'][m] for n in ns],ddof=1)) if len(ns)>1 else 0.)
                        for m in methods[ns[0]]['metrics']} for v,ns in groups.items()}
        # Previous systems receive structured conditions and verified facts:
        # reference rows only, not an equal-input end-to-end comparison.
        reference={}
        old,_=load_policy(ROOT/'checkpoints/rl_v1/seed19/value.pt')
        for n,policy in [('previous_structured_rl',old),('previous_structured_rule',BudgetAwarePolicy.load(ROOT/'reports/optimized/planner.json'))]:
            old_rows=old_evaluate(episodes,policy,config=config);reference[n]=old_summarize(old_rows)
        paired={}
        feasible=np.array([any(ep.grades.values()) for ep in episodes])
        def vector(group):return np.mean([[r['metrics']['ndcg'] for r in all_rows[n]] for n in groups[group]],axis=0)
        for base in ('pretrained_only','pooling','attention','shuffled_query','mc_control','fixed_pairs_same_reader'):
            delta=(vector(chosen)-vector(base))[feasible]
            rng=np.random.default_rng(20261211)
            means=delta[rng.integers(len(delta),size=(2000,len(delta)))].mean(1)
            paired[base]=dict(mean=float(delta.mean()),ci95=[float(v) for v in np.quantile(means,[.025,.975])])
        report['splits'][split]=dict(methods=methods,aggregates=aggregates,paired_ndcg=paired,privileged_input_reference=reference)
        (args.output/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for m in frozen.values():assert digest(ROOT/m['path'])==m['sha256']
    export_demo([e for e in data if e.split=='train'][0],ROOT/'examples/raw_agent')
    print('Audited',report['audited_trajectories'],'raw-agent trajectories',flush=True)

if __name__=='__main__':main()
