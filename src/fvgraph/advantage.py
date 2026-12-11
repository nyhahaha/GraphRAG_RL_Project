"""Stop-relative feedback value: on-policy actor/value fitting with exact
training-only prefix-STOP feedback. Inference has no evaluator or gold labels.

The prefix comparator is assessed AFTER collection. It depends on the prefix,
not on the current sampled action. It is a legal policy-gradient baseline;
prediction errors still make greedy value-based inference approximate.
"""
import copy
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .environment import FEATURES
from .learning import ValueNet,FeedbackPolicy,heuristic,evaluate,summarize,selection_key


class AdvantagePolicy(FeedbackPolicy):
    def values(self,env,actions=None,features=None):
        actions,q=super().values(env,actions,features)
        if "STOP" in actions:q[actions.index("STOP")]=0.
        return actions,q


def distribution(model,features,actions,epsilon,rule_index,temperature=.7):
    logits=model(torch.from_numpy(features))/temperature
    if "STOP" in actions:
        mask=torch.tensor([a!="STOP" for a in actions],dtype=torch.float32)
        logits=logits*mask  # STOP feedback value is identically zero.
    pi=torch.softmax(logits,dim=0)
    exploration=torch.ones(len(actions),dtype=torch.float32)*(.5/len(actions))
    exploration[rule_index]+=.5
    return (1-epsilon)*pi+epsilon*exploration


def collect(ep,model,rng,epsilon,config,*,feedback=True):
    env=ep.environment(**config);history=[];prefixes=[]
    while not env.done:
        actions=env.actions();features=env.features(actions)
        rule=heuristic(env,"constraint_rule");rule_index=actions.index(rule)
        with torch.no_grad():mu=distribution(model,features,actions,epsilon,rule_index).numpy()
        idx=rng.choices(range(len(actions)),weights=mu,k=1)[0]
        # Store only the CURRENT recommendation. Its score is not obtained yet.
        prefixes.append(dict(recommendation=list(env.recommendation()),cost=0.))
        cost=-env.step(actions[idx])
        history.append(dict(features=features,actions=actions,index=idx,epsilon=epsilon,
                            rule_index=rule_index,cost=cost))
    result=env.result()
    final=ep.judge(result)["utility"] if feedback else 0.
    remaining_cost=0.
    for step,prefix in zip(reversed(history),reversed(prefixes)):
        remaining_cost+=step["cost"]
        # Offline terminal scoring of "stop at that prefix". Never supplied to
        # Environment or action selection. No hidden future observation used.
        baseline=ep.judge(prefix)["utility"] if feedback else 0.
        step["target"]=float(final-remaining_cost-baseline)
        step["stop_feedback"]=float(baseline)
        step["remaining_cost"]=float(remaining_cost)
    result["feedback_final_utility"]=final
    return history,result


def train_advantage(train,val,*,seed,epochs,folder,config,feedback=True):
    torch.manual_seed(seed);rng=random.Random(seed);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    model=ValueNet();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    initial=copy.deepcopy(model.state_dict());initialvec=torch.cat([p.detach().flatten() for p in model.parameters()]).clone()
    history=[];best=None;best_state=None;best_epoch=0;updates=0;feedback_records=[]
    for epoch in range(epochs+1):
        losses=[]
        if epoch:
            order=list(train);rng.shuffle(order);epsilon=max(.10,.65*(1-epoch/(epochs+1)))
            for start in range(0,len(order),6):
                # Model is unchanged during each on-policy collection batch.
                batch=[]
                for ep in order[start:start+6]:
                    steps,result=collect(ep,model,rng,epsilon,config,feedback=feedback)
                    batch.extend(steps)
                    if len(feedback_records)<30:
                        feedback_records.append(dict(request_id=ep.request.id,final_recommendation=result["recommendation"],final_utility=result["feedback_final_utility"],
                            action_feedback=[dict(action=s["actions"][s["index"]],target=s["target"],stop_feedback=s["stop_feedback"],remaining_cost=s["remaining_cost"]) for s in steps]))
                actor=[];value=[]
                for step in batch:
                    mu=distribution(model,step["features"],step["actions"],step["epsilon"],step["rule_index"])
                    target=torch.tensor(step["target"],dtype=torch.float32)
                    actor.append(-mu[step["index"]].clamp_min(1e-10).log()*target.detach())
                    if step["actions"][step["index"]]!="STOP":
                        pred=model(torch.from_numpy(step["features"][step["index"]]))
                        value.append(nn.functional.smooth_l1_loss(pred,target))
                # The actor uses the prefix-only baseline; value regression
                # teaches an explicit, inference-readable feedback value.
                loss=torch.stack(actor).mean()+.75*torch.stack(value).mean()
                optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
                updates+=1;losses.append(float(loss))
        metric=summarize(evaluate(val,AdvantagePolicy([model]),config=config))
        key=selection_key(metric)
        if best is None or key>best:best=key;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch
        history.append(dict(epoch=epoch,validation=metric,loss=float(np.mean(losses)) if losses else None))
        (folder/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        print(f"FV2 feedback={feedback} seed={seed} epoch={epoch} val={metric['feasible_ndcg']:.4f} reads={metric['reads']:.3f}",flush=True)
    model.load_state_dict(best_state)
    # Nonnegative margins cannot force an estimated-negative search merely to
    # inflate a no-feedback control's coverage.
    choices=[]
    for margin in [0.,.03,.08]:
        metric=summarize(evaluate(val,AdvantagePolicy([model],margin),config=config))
        choices.append((selection_key(metric),margin,metric))
    _,margin,metric=max(choices,key=lambda x:(x[0],-x[1]))
    delta=float(torch.norm(torch.cat([p.detach().flatten() for p in model.parameters()])-initialvec))
    saved=dict(version="FV-Graph-2",features=FEATURES,state_dict=best_state,initial_state=initial,
               seed=seed,selected_epoch=best_epoch,stop_margin=margin,updates=updates,parameter_l2=delta,
               environment=config,terminal_feedback=feedback)
    with (folder/"value.pt").open("wb") as f:torch.save(saved,f)
    (folder/"feedback_samples.json").write_text(json.dumps(feedback_records,ensure_ascii=False,indent=2),encoding="utf-8")
    return AdvantagePolicy([model],margin),dict(seed=seed,selected_epoch=best_epoch,stop_margin=margin,updates=updates,parameter_l2=delta,validation=metric)
