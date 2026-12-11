"""Raw text -> learned tool/candidate decisions -> cited recommendation.

Perception pretraining is explicitly supervised on TRAIN annotations. RL then
jointly updates text, graph and Q parameters, with no teacher action policy.
"""
import copy
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .agent_data import environment_for
from .agent_eval import judge_raw, candidate_labels, terminal_values
from .agent_runtime import load_agent, save_ensemble
from .agent_model import Tokenizer, GraphQNet, RawAgent, EnsembleRawAgent, observe, pack,run_batch


def annotate(ep, loaded, obs):
    """Add TRAIN targets separately; pack() never includes these fields."""
    from .evidence import classify
    cert = np.full(len(obs['types']),-100,np.int64)
    labels = candidate_labels(ep,list(loaded))
    for c,i in obs['candidate_nodes'].items(): cert[i] = labels[c]
    source = np.full((len(obs['types']),3),-100,np.int64)
    keys = ('material','strength','temperature')
    conditions = {c.key:c for c in ep.request.conditions}
    statuses = {'support':1,'conflict':2,'out_of_scope':3}
    for sid in loaded:
        node = obs['source_nodes'][sid]; source[node] = 0
        packet = ep.packets[sid]
        for fact in packet.facts:
            source[node,keys.index(fact.key)] = statuses[classify(conditions[fact.key],fact,packet.text)]
    return dict(obs=obs,cert=cert,source=source,terminal=np.asarray(terminal_values(ep,list(loaded),obs['actions']),np.float32))


def auxiliary_loss(model, records, data=None, output=None):
    data = pack([r['obs'] for r in records]) if data is None else data
    output = model(data) if output is None else output
    q, cert_logits, source_logits = output
    n = data['types'].shape[1]
    cert = torch.full((len(records),n),-100,dtype=torch.long)
    source = torch.full((len(records),n,3),-100,dtype=torch.long)
    for i,r in enumerate(records):
        cert[i,:len(r['cert'])] = torch.from_numpy(r['cert'])
        source[i,:len(r['source'])] = torch.from_numpy(r['source'])
    cert_loss = nn.functional.cross_entropy(cert_logits.reshape(-1,3),cert.reshape(-1),weight=torch.tensor([1.,3.,2.]))
    active = source != -100
    source_loss = nn.functional.cross_entropy(source_logits[active],source[active]) if active.any() else cert_loss*0
    terminal=torch.full_like(q,float('nan'))
    for i,r in enumerate(records):terminal[i,:len(r['terminal'])]=torch.from_numpy(r['terminal'])
    valid=torch.isfinite(terminal)
    terminal_loss=(nn.functional.smooth_l1_loss(q[valid],terminal[valid],reduction='none')*(1+2*(terminal[valid]>0))).mean() if valid.any() else cert_loss*0
    return cert_loss+source_loss+terminal_loss


def pretrain(train,model,tokenizer,rng,config,epochs=8):
    records = []
    for ep in train:
        for _ in range(3):
            env = environment_for(ep,config,rng.choice((0,1,2,3,6)))
            # Supervised perception states: random subsets, not expert action
            # demonstrations or privileged oracle choices of useful sources.
            ids = rng.sample(list(ep.graph.sources),rng.randint(0,min(6,len(ep.graph.sources))))
            env.texts = {sid:ep.packets[sid].text for sid in ids}; env.visible.update(ids)
            env.reads = env.steps = len(ids)
            records.append(annotate(ep,env.texts,observe(env,tokenizer)))
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    history = []
    for epoch in range(epochs):
        rng.shuffle(records); losses = []
        for start in range(0,len(records),32):
            loss = auxiliary_loss(model,records[start:start+32])
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.); optimizer.step()
            losses.append(float(loss))
        history.append(float(np.mean(losses)))
        print('perception pretrain',epoch+1,history[-1],flush=True)
    return history


def collect(ep,agent,rng,epsilon,config,feedback=True,n_step=3):
    env = environment_for(ep,config,rng.choice((0,1,2,3,6)))
    trajectory, prefixes = [], []
    explore_episode=rng.random()<epsilon
    exploratory_reads=rng.randint(1,env.max_reads)
    while not env.done:
        obs = observe(env,agent.tokenizer)
        record = dict(obs=obs,cert=np.full(len(obs['types']),-100,np.int64),source=np.full((len(obs['types']),3),-100,np.int64))
        if explore_episode:
            # Episode-level random read budgets expose multi-source states.
            # No source relevance rule, teacher action or reward is consulted.
            navigation=[a for a in obs['actions'] if a.partition(':')[0] in ('READ','EXPAND','SEARCH')]
            terminal=[a for a in obs['actions'] if a=='ANSWER' or a.startswith('SUBMIT:')]
            eligible=navigation if env.reads<exploratory_reads and navigation else terminal or navigation
            kinds=sorted({a.partition(':')[0] for a in eligible})
            kind=rng.choice(kinds)
            action=rng.choice([a for a in eligible if a.partition(':')[0]==kind])
        else: action = agent.choose(env)
        prefixes.append(env.prefix())
        cost = -env.step(action)
        nxt = observe(env,agent.tokenizer) if not env.done else None
        trajectory.append(dict(record=record,index=obs['actions'].index(action),cost=cost,nxt=nxt,done=env.done,loaded=prefixes[-1]['read_sources']))
    result = env.result()
    if feedback:
        for step in trajectory: step['record']=annotate(ep,step['loaded'],step['record']['obs'])
    before = [judge_raw(ep,p)['utility'] for p in prefixes] if feedback else [0.]*len(trajectory)
    final = judge_raw(ep,result)['utility'] if feedback else 0.
    after = before[1:]+[final]
    rewards = [v-u-s['cost'] for u,v,s in zip(before,after,trajectory)]
    returns = np.cumsum(rewards[::-1])[::-1]
    replay = []
    for i,s in enumerate(trajectory):
        if s['record']['obs']['actions'][s['index']] == 'ANSWER': continue
        end = min(i+n_step,len(trajectory)); last = trajectory[end-1]
        replay.append(dict(record=s['record'],index=s['index'],reward=sum(rewards[i:end]),
                           nxt=last['nxt'],done=last['done'],ret=float(returns[i])))
    result.update(training_return=sum(rewards),initial_utility=before[0],final_utility=final)
    return replay,result


def evaluate_agent(episodes,agent,config,templates=(4,5,7),balanced=False):
    rows = []
    from .agent_data import template_schedule
    schedule=template_schedule(episodes,templates) if balanced else [templates[i%len(templates)] for i in range(len(episodes))]
    environments=[environment_for(ep,config,schedule[i]) for i,ep in enumerate(episodes)]
    for ep,row in zip(episodes,run_batch(agent,environments)):
        row.update(request_id=ep.request.id,metrics=judge_raw(ep,row));rows.append(row)
    return rows


def summarize(rows):
    out = {k:float(np.mean([r[k] for r in rows])) for k in ('reads','lookups','steps','cost')}
    out.update({k:float(np.mean([r['metrics'][k] for r in rows])) for k in ('ndcg','recall','false_fraction','reward')})
    feasible = [r for r in rows if r['metrics']['feasible']]
    out.update(feasible_ndcg=float(np.mean([r['metrics']['ndcg'] for r in feasible])) if feasible else 0.,
               any_hit=float(np.mean([r['metrics']['hits']>0 for r in feasible])) if feasible else 0.,episodes=len(rows))
    outputs=sum(r['metrics']['outputs'] for r in rows)
    out.update(grounded_precision=sum(r['metrics']['hits'] for r in rows)/outputs if outputs else 0.,
               outputs_per_request=outputs/len(rows),abstention_rate=float(np.mean([not r['recommendation'] for r in rows])))
    return out


def key(metric): return (metric['reward'],metric['feasible_ndcg'],-metric['false_fraction'],-metric['cost'])


def train(train,val,*,seed,epochs,folder,config,attention=True,pretrain_epochs=8,feedback=True,n_step=1,warmstart=None,mc_weight=0.,evidence_bottleneck=False,resume_selected=False,learning_rate=.0005):
    if any(e.split!='train' for e in train) or any(e.split!='validation' for e in val): raise ValueError('Bad partitions')
    started=time.perf_counter(); torch.manual_seed(seed); rng=random.Random(seed)
    tokenizer=Tokenizer.fit(train); model=GraphQNet(len(tokenizer.vocabulary),attention=attention,evidence_bottleneck=evidence_bottleneck)
    initial=copy.deepcopy(model.state_dict())
    if warmstart:
        with Path(warmstart).open('rb') as f:warm=torch.load(f,map_location='cpu',weights_only=True)
        if warm['vocabulary']!=tokenizer.vocabulary or warm['attention']!=attention:raise ValueError('Incompatible perception warmstart')
        loaded=model.load_state_dict(warm['state_dict'] if resume_selected else warm['pretrained_state'],strict=False)
        if loaded.unexpected_keys or any(not k.startswith('evidence_projection.') for k in loaded.missing_keys):raise ValueError('Incompatible checkpoint parameters')
        warmup=[]
    else:warmup=pretrain(train,model,tokenizer,rng,config,epochs=pretrain_epochs) if pretrain_epochs else []
    pretrained=copy.deepcopy(model.state_dict()); target=copy.deepcopy(model)
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)
    agent=RawAgent(model,tokenizer)
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    replay=[]; priorities=[]; history=[]; best=None; selected=None; best_epoch=updates=steps_seen=0
    for epoch in range(epochs+1):
        losses=[]
        if epoch:
            order=list(train); rng.shuffle(order)
            epsilon=max(.15,.85*(1-(epoch-1)/max(1,epochs)))
            for ei,ep in enumerate(order):
                trans,result=collect(ep,agent,rng,epsilon,config,feedback=feedback,n_step=n_step)
                replay.extend(trans); priorities.extend([max(priorities,default=1.)]*len(trans)); steps_seen+=result['steps']
                if len(replay)>12000: replay=replay[-12000:]; priorities=priorities[-12000:]
                if len(replay)<64 or ei%4: continue
                for _ in range(2):
                    weights=np.power(np.asarray(priorities)+1e-4,.6); weights/=weights.sum()
                    ids=rng.choices(range(len(replay)),weights=weights,k=32)
                    batch=[replay[i] for i in ids]; records=[r['record'] for r in batch]
                    data=pack([r['obs'] for r in records]); output=model(data)
                    values=output[0][torch.arange(len(batch)),torch.tensor([r['index'] for r in batch])]
                    y=torch.tensor([r['reward'] for r in batch],dtype=torch.float32)
                    with torch.no_grad():
                        active=[(i,r['nxt']) for i,r in enumerate(batch) if not r['done']]
                        if active:
                            nxt=pack([o for _,o in active]); online=model(nxt)[0]; slow=target(nxt)[0]
                            j=online.argmax(1); next_value=slow[torch.arange(len(active)),j]
                            for (i,_),v in zip(active,next_value):y[i]+=v
                    mc=torch.tensor([r['ret'] for r in batch],dtype=torch.float32)
                    beta=.4+.6*epoch/max(1,epochs)
                    importance=torch.tensor((len(replay)*weights[ids])**(-beta),dtype=torch.float32)
                    importance/=importance.max()
                    td=nn.functional.smooth_l1_loss(values,y,reduction='none')+mc_weight*nn.functional.smooth_l1_loss(values,mc,reduction='none')
                    loss=(importance*td).mean()
                    if feedback:loss=loss+.15*auxiliary_loss(model,records,data,output)
                    optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
                    for i,error in zip(ids,(values-y).detach().abs().tolist()):priorities[i]=error+1e-4
                    with torch.no_grad():
                        for p,tp in zip(model.parameters(),target.parameters()):tp.mul_(.99).add_(p,alpha=.01)
                    losses.append(float(loss));updates+=1
        metric=summarize(evaluate_agent(val,agent,config)); score=key(metric)
        if best is None or score>best:best,selected,best_epoch=score,copy.deepcopy(model.state_dict()),epoch
        history.append(dict(epoch=epoch,validation=metric,updates=updates,steps_seen=steps_seen,loss=float(np.mean(losses)) if losses else None))
        (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        interim=dict(version='RawGraphAgent-2',state_dict=selected,initial_state=initial,pretrained_state=pretrained,
                     vocabulary=tokenizer.vocabulary,hidden=model.hidden,attention=attention,margin=0.,seed=seed,
                     environment=config,selected_epoch=best_epoch,epochs_completed=epoch,updates=updates,
                     pretrain_epochs=pretrain_epochs,terminal_feedback=feedback,n_step=n_step,mc_weight=mc_weight,evidence_bottleneck=evidence_bottleneck)
        with (folder/'agent.pt').open('wb') as f:torch.save(interim,f)
        print('RawAgent',attention,seed,epoch,'ndcg',round(metric['feasible_ndcg'],4),'false',round(metric['false_fraction'],4),'reads',round(metric['reads'],3),flush=True)
    model.load_state_dict(selected);model.eval()
    choices=[]
    for margin in (0.,.03,.08):
        metric=summarize(evaluate_agent(val,RawAgent(model,tokenizer,margin),config));choices.append((key(metric),margin,metric))
    _,margin,metric=max(choices,key=lambda x:(x[0],-x[1]))
    saved=dict(version='RawGraphAgent-2',state_dict=selected,initial_state=initial,pretrained_state=pretrained,
               vocabulary=tokenizer.vocabulary,hidden=model.hidden,attention=attention,margin=margin,
               seed=seed,environment=config,selected_epoch=best_epoch,epochs=epochs,updates=updates,
               pretrain_epochs=pretrain_epochs,terminal_feedback=feedback,n_step=n_step,mc_weight=mc_weight,evidence_bottleneck=evidence_bottleneck)
    with (folder/'agent.pt').open('wb') as f:torch.save(saved,f)
    deltas={name:float(torch.sqrt(sum(((selected[k]-pretrained[k])**2).sum() for k in selected if k.startswith(prefix))))
            for name,prefix in [('text',('text.',)),('graph',('query_proj.','key_proj.','value_proj.','norm.','fusion.')),('q',('advantage.','value.')) ]}
    info=dict(seed=seed,selected_epoch=best_epoch,margin=margin,validation=metric,updates=updates,steps_seen=steps_seen,
              parameters=sum(p.numel() for p in model.parameters()),pretraining_loss=warmup,rl_parameter_changes=deltas,
              seconds=time.perf_counter()-started,pretrain_epochs=pretrain_epochs,n_step=n_step,mc_weight=mc_weight,warmstart=str(warmstart) if warmstart else None,evidence_bottleneck=evidence_bottleneck,resume_selected=resume_selected,learning_rate=learning_rate)
    (folder/'selection.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    return RawAgent(model,tokenizer,margin),info

