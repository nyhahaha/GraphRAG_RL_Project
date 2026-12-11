"""Monte Carlo policy iteration with sampled-state branched rollouts.

Every action target comes from an actually executed, budget-respecting suffix
in a TRAIN environment. Inference is a neural action-value argmax, never a
lookahead search or hand-coded scheduler. Extra TRAIN interactions are counted.
"""
import copy
import json
import random
import time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from torch import nn
from .ppo import ObservationSchema
from .qlearning import ActionValue, DoubleQPolicy
from .learning import evaluate, summarize, selection_key


def branched_targets(ep, policy, rng, config, epsilon, *, feedback=True):
    env = ep.environment(**config); snapshots = []; interactions = 0
    while not env.done:
        snapshots.append(copy.deepcopy(env))
        actions = env.actions()
        action = rng.choice(actions) if rng.random() < epsilon else policy.choose(env, actions)
        env.step(action); interactions += 1
    # Select a state only after completing the behavior trajectory. Neither
    # state sampling nor behavior action selection uses evaluator results.
    state = rng.choice(snapshots)
    actions = state.actions(); x = policy.schema.encode(state, actions)
    finals = []
    for action in actions:
        branch = copy.deepcopy(state)
        branch.step(action); interactions += 1
        while not branch.done:
            legal = branch.actions()
            # Frozen greedy continuation makes targets refer to one current
            # policy, reducing variance versus independently random suffixes.
            branch.step(policy.choose(branch, legal)); interactions += 1
        finals.append(branch.result())
    baseline = ep.judge(dict(recommendation=state.recommendation(), cost=0.))["utility"] if feedback else 0.
    y = [(ep.judge(r)["utility"] if feedback else 0.) - baseline - (r["cost"] - state.total_cost) for r in finals]
    # STOP is exactly zero, including when other actions have delayed value.
    if "STOP" in actions:
        assert abs(y[actions.index("STOP")]) < 1e-8
    return dict(x=x, y=np.asarray(y, np.float32)), dict(interactions=interactions, suffixes=len(finals))


def train_rollout_value(train, val, *, seed, epochs, folder, config, rich=True, feedback=True,
                         learning_rate=.001, update_epochs=4, batch_episodes=12):
    if any(e.split != "train" for e in train) or any(e.split != "validation" for e in val):
        raise ValueError("Invalid train/validation partition")
    started = time.perf_counter(); torch.manual_seed(seed); rng = random.Random(seed)
    schema = ObservationSchema.fit(train, rich)
    model = ActionValue(schema.size); initial = copy.deepcopy(model.state_dict())
    policy = DoubleQPolicy([model], schema)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    history, replay = [], []
    best, selected, best_epoch = None, None, 0
    updates = episodes_seen = interactions = suffixes = 0
    for epoch in range(epochs + 1):
        losses = []
        if epoch:
            order = list(train); rng.shuffle(order)
            epsilon = max(.1, .6 * (1 - (epoch - 1) / max(1, epochs)))
            for start in range(0, len(order), batch_episodes):
                # Behavior model frozen during this collection batch.
                fresh = []
                for ep in order[start:start + batch_episodes]:
                    record, counts = branched_targets(ep, policy, rng, config, epsilon, feedback=feedback)
                    fresh.append(record); episodes_seen += 1
                    interactions += counts["interactions"]; suffixes += counts["suffixes"]
                replay.extend(fresh)
                replay = replay[-384:]  # bounded recent-policy replay only
                for _ in range(update_epochs):
                    batch = fresh + rng.sample(replay, min(len(replay), 24))
                    actor_losses, regression = [], []
                    for row in batch:
                        pred = model(torch.from_numpy(row["x"]))
                        y = torch.from_numpy(row["y"])
                        # Regression calibrates STOP; listwise policy improvement
                        # emphasizes alternatives compared at the SAME state.
                        regression.append(nn.functional.smooth_l1_loss(pred, y))
                        actor_losses.append(-(torch.softmax(y / .2, 0) * torch.log_softmax(pred / .2, 0)).sum())
                    loss = torch.stack(regression).mean() + .1 * torch.stack(actor_losses).mean()
                    optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.)
                    optimizer.step(); updates += 1; losses.append(float(loss))
        metric = summarize(evaluate(val, policy, config=config)); key = selection_key(metric)
        if best is None or key > best:
            best, selected, best_epoch = key, copy.deepcopy(model.state_dict()), epoch
        history.append(dict(epoch=epoch, validation=metric, updates=updates, episodes_seen=episodes_seen,
                            interactions=interactions, suffixes=suffixes, loss=float(np.mean(losses)) if losses else None))
        (folder / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"RolloutValue rich={rich} feedback={feedback} seed={seed} epoch={epoch} ndcg={metric['feasible_ndcg']:.4f} reads={metric['reads']:.3f} interactions={interactions}", flush=True)
    model.load_state_dict(selected); model.eval()
    choices = []
    for margin in (0., .03, .08):
        metric = summarize(evaluate(val, DoubleQPolicy([model], schema, margin), config=config))
        choices.append((selection_key(metric), margin, metric))
    _, margin, metric = max(choices, key=lambda x: (x[0], -x[1]))
    saved = dict(version="FV-Graph-RolloutValue-1", schema=asdict(schema), state_dict=[selected],
                 initial_state=[initial], seed=seed, selected_epoch=best_epoch, stop_margin=margin,
                 environment=config, terminal_feedback=feedback, updates=updates, episodes_seen=episodes_seen,
                 interactions=interactions, suffixes=suffixes,
                 hyperparameters=dict(epochs=epochs, learning_rate=learning_rate, update_epochs=update_epochs,
                                      batch_episodes=batch_episodes, ranking_weight=.1, target_temperature=.2))
    with (folder / "value.pt").open("wb") as f: torch.save(saved, f)
    delta = float(torch.sqrt(sum(((selected[k] - initial[k]) ** 2).sum() for k in selected)))
    summary = dict(seed=seed, selected_epoch=best_epoch, stop_margin=margin, updates=updates,
                   episodes_seen=episodes_seen, interactions=interactions, suffixes=suffixes, parameter_l2=delta,
                   parameters=sum(p.numel() for p in model.parameters()), validation=metric,
                   seconds=time.perf_counter() - started, schema=asdict(schema))
    (folder / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return DoubleQPolicy([model], schema, margin), summary
