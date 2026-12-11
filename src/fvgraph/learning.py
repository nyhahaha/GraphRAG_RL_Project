"""Terminal-feedback value learning with variable legal graph actions.

Double DQN + factual Monte Carlo auxiliary targets. No privileged teacher or
gold condition status enters network features. Approximation/off-policy errors
remain possible; this is an executable algorithm, not a convergence claim.
"""
import copy
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .environment import FEATURES


class ValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(len(FEATURES),64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self,x):return self.net(x).squeeze(-1)


class FeedbackPolicy:
    def __init__(self,models,stop_margin=0.):
        self.models=list(models);self.stop_margin=stop_margin
        if not self.models:raise ValueError("A trained value model is required")

    def values(self,env,actions=None,features=None):
        actions=env.actions() if actions is None else actions
        x=torch.from_numpy(env.features(actions) if features is None else features)
        with torch.no_grad():q=torch.stack([m(x) for m in self.models]).mean(0).numpy()
        return actions,q

    def choose(self,env,actions=None,features=None):
        actions,q=self.values(env,actions,features)
        others=[i for i,a in enumerate(actions) if a!="STOP"]
        if not others:return "STOP"
        best=max(others,key=lambda i:(float(q[i]),-i))
        if "STOP" in actions and q[best]-q[actions.index("STOP")]<=self.stop_margin:return "STOP"
        return actions[best]


def heuristic(env,method="constraint_rule"):
    actions=env.actions();read=[a for a in actions if a.startswith("READ:")]
    rec=env.recommendation()
    if len(rec)>=env.request.k or actions==("STOP",):return "STOP"
    if method in ("dense","constraint_dense"):
        if read:return max(read,key=lambda a:(env.graph.sources[a[5:]].relevance,a))
        keys=env.request.query_keys if method=="dense" else env.request.query_keys[1:]+env.request.query_keys[:1]
        for key in keys:
            if "SEARCH:"+key in actions:return "SEARCH:"+key
        return next((a for a in actions if a.startswith("EXPAND:")),"STOP")
    x=env.features(actions)
    choices=[i for i,a in enumerate(actions) if a!="STOP"]
    if not choices:return "STOP"
    if method=="coverage":
        score=lambda i:float(x[i,19]*2+x[i,13]+x[i,12])
    elif method=="myopic":
        # Optimistic immediate completion proxy; no terminal learned value.
        score=lambda i:float(x[i,21]*x[i,16]+.1*x[i,14]+.01*x[i,12]-.04*x[i,10])
    elif method=="constraint_rule":
        # Deliberately strong: prefer new evidence for a promising partially
        # supported candidate, reject known conflicts, and use same tools.
        score=lambda i:float(2*x[i,14]+2*x[i,16]+x[i,18]+x[i,15]-.8*x[i,17]+.2*x[i,12]+.05*x[i,9])
    else:raise ValueError(method)
    return actions[max(choices,key=lambda i:(score(i),-i))]


def rollout(episode,policy=None,*,method=None,rng=None,epsilon=0.,config=None,record_values=False,feedback=True):
    env=episode.environment(**(config or {}));transitions=[];values=[]
    while not env.done:
        actions=env.actions();features=env.features(actions)
        if rng is not None and rng.random()<epsilon:
            if rng.random()<.5:
                action=heuristic(env,"constraint_rule")
            else:action=rng.choice(actions)
        else:action=heuristic(env,method) if method else policy.choose(env,actions,features)
        if record_values and policy is not None:
            _,q=policy.values(env,actions,features)
            stop=float(q[actions.index("STOP")]) if "STOP" in actions else None
            values.append(dict(action=action,q=float(q[actions.index(action)]),q_stop=stop,
                               feedback_value=float(q[actions.index(action)]-stop) if stop is not None else None))
        reward=env.step(action)
        next_features=env.features() if not env.done else np.empty((0,len(FEATURES)),np.float32)
        transitions.append([features[actions.index(action)].copy(),reward,next_features.copy(),env.done])
    result=env.result();metrics=episode.judge(result)
    # Final recommendation feedback is assigned only now, after termination.
    if feedback:transitions[-1][1]+=metrics["utility"]
    ret=0.;replay=[]
    for feat,reward,nxt,done in reversed(transitions):
        ret=reward+ret
        replay.append((feat,float(reward),nxt,bool(done),float(ret)))
    replay.reverse()
    result.update(metrics=metrics,value_trace=values)
    return result,replay


def evaluate(episodes,policy=None,*,method=None,config=None,record_values=False):
    return [rollout(e,policy,method=method,config=config,record_values=record_values)[0] for e in episodes]


def summarize(rows):
    fields=("ndcg","recall","false_fraction","reward","outputs")
    out={k:float(np.mean([r["metrics"][k] for r in rows])) for k in fields}
    out.update({k:float(np.mean([r[k] for r in rows])) for k in ("reads","lookups","steps","chars","cost")})
    feasible=[r for r in rows if r["metrics"]["feasible"]]
    out.update(episodes=len(rows),feasible_episodes=len(feasible),
               feasible_ndcg=float(np.mean([r["metrics"]["ndcg"] for r in feasible])) if feasible else 0.,
               any_hit=float(np.mean([r["metrics"]["hits"]>0 for r in feasible])) if feasible else 0.)
    return out


def selection_key(metric):
    return (-metric["false_fraction"],metric["feasible_ndcg"],metric["recall"],-metric["cost"])


def train_value(train,val,*,seed,epochs,folder,config,feedback=True):
    import json
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed);rng=random.Random(seed)
    model=ValueNet();target=copy.deepcopy(model);optimizer=torch.optim.Adam(model.parameters(),lr=.0015)
    initial=torch.cat([p.detach().flatten() for p in model.parameters()]).clone()
    replay=[];updates=0;history=[];best=None;selected=None;best_epoch=0
    # All initial replay also obtains labels from complete executed trajectories;
    # the warmup behavior sees only public metadata, never private grades.
    for ep in train[:min(72,len(train))]:
        _,trans=rollout(ep,method=rng.choice(["dense","constraint_rule","coverage"]),config=config,feedback=feedback)
        replay.extend(trans)
    def update():
        nonlocal updates
        if len(replay)<48:return None
        batch=rng.sample(replay,48)
        x=torch.tensor(np.stack([r[0] for r in batch]),dtype=torch.float32)
        returns=torch.tensor([r[4] for r in batch],dtype=torch.float32)
        targets=[r[1] for r in batch]
        with torch.no_grad():
            active=[(i,r[2]) for i,r in enumerate(batch) if not r[3]]
            if active:
                xx=torch.from_numpy(np.concatenate([nxt for _,nxt in active]))
                online=model(xx);target_values=target(xx);offset=0
                for i,nxt in active:
                    idx=offset+int(online[offset:offset+len(nxt)].argmax())
                    targets[i]+=float(target_values[idx]);offset+=len(nxt)
        td=torch.tensor(targets,dtype=torch.float32)
        q=model(x)
        loss=nn.functional.smooth_l1_loss(q,td)+.25*nn.functional.smooth_l1_loss(q,returns)
        optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        updates+=1
        if updates%80==0:target.load_state_dict(model.state_dict())
        return float(loss)
    # Initial behavior is a true untrained comparator, frozen before updates.
    initial_state=copy.deepcopy(model.state_dict())
    for epoch in range(epochs+1):
        losses=[]
        if epoch:
            order=list(train);rng.shuffle(order)
            epsilon=max(.12,.8*(1-epoch/(epochs+1)))
            for ep in order:
                _,trans=rollout(ep,FeedbackPolicy([model]),rng=rng,epsilon=epsilon,config=config,feedback=feedback)
                replay.extend(trans)
                if len(replay)>18000:replay[:]=replay[-18000:]
                for _ in range(3):
                    loss=update()
                    if loss is not None:losses.append(loss)
        policy=FeedbackPolicy([model]);metric=summarize(evaluate(val,policy,config=config))
        key=selection_key(metric)
        if best is None or key>best:
            best=key;selected=copy.deepcopy(model.state_dict());best_epoch=epoch
        history.append(dict(epoch=epoch,validation=metric,mean_loss=float(np.mean(losses)) if losses else None))
        (folder/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        print(f"seed={seed} epoch={epoch} val_ndcg={metric['feasible_ndcg']:.4f} val_reads={metric['reads']:.3f} updates={updates}",flush=True)
    model.load_state_dict(selected)
    # Margin selection is validation-only; maximize quality before cost.
    choices=[]
    for margin in [-.15,0.,.15]:
        metric=summarize(evaluate(val,FeedbackPolicy([model],margin),config=config))
        choices.append((selection_key(metric),margin,metric))
    _,margin,metric=max(choices,key=lambda x:(x[0],-abs(x[1])))
    delta=float(torch.norm(torch.cat([p.detach().flatten() for p in model.parameters()])-initial))
    saved=dict(version="FV-Graph-1",features=FEATURES,state_dict=selected,initial_state=initial_state,
               seed=seed,selected_epoch=best_epoch,stop_margin=margin,updates=updates,parameter_l2=delta,
               environment=config,terminal_feedback=feedback)
    # PyTorch 2.0 Windows filename writer fails on this workspace's CJK path;
    # the ordinary Python binary stream supports it correctly.
    with (folder/"value.pt").open("wb") as handle:torch.save(saved,handle)
    (folder/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    return FeedbackPolicy([model],margin),dict(seed=seed,selected_epoch=best_epoch,stop_margin=margin,
                                             updates=updates,parameter_l2=delta,validation=metric)


def load_policy(path,*,untrained=False):
    with Path(path).open("rb") as f:saved=torch.load(f,map_location="cpu",weights_only=True)
    if saved["version"]=="FV-Graph-PPO-1":
        from .ppo import restore_ppo
        return restore_ppo(saved,untrained),saved
    if saved["version"] in ("FV-Graph-DoubleQ-1","FV-Graph-RolloutValue-1"):
        from .qlearning import restore_double_q
        return restore_double_q(saved,untrained),saved
    if tuple(saved["features"])!=FEATURES:raise ValueError("Feature schema mismatch")
    model=ValueNet();model.load_state_dict(saved["initial_state"] if untrained else saved["state_dict"]);model.eval()
    if saved["version"]=="FV-Graph-2":
        from .advantage import AdvantagePolicy
        cls=AdvantagePolicy
    else:cls=FeedbackPolicy
    return cls([model],0. if untrained else saved["stop_margin"]),saved
