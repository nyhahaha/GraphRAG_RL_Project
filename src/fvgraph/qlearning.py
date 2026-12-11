"""Multi-step clipped double-Q on stop-relative potential rewards.

Actual training trajectories supply every target; no expert actions or
training-fact frequency priors. STOP's incremental return is exactly zero.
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
from .learning import evaluate, summarize, selection_key


class ActionValue(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(size, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.normal_(self.net[-1].weight, std=.01)
        nn.init.constant_(self.net[-1].bias, .2)

    def forward(self, x):
        return self.net(x).squeeze(-1) * (1 - x[..., 8])


class DoubleQPolicy:
    def __init__(self, models, schema, margin=0.):
        self.models, self.schema, self.margin = list(models), schema, margin

    def values(self, env, actions=None, features=None):
        actions = env.actions() if actions is None else actions
        x = torch.from_numpy(self.schema.encode(env, actions, features))
        with torch.no_grad():
            q = torch.stack([m(x) for m in self.models]).mean(0).numpy()
        return actions, q

    def choose(self, env, actions=None, features=None):
        actions, q = self.values(env, actions, features)
        non_stop = [i for i, a in enumerate(actions) if a != "STOP"]
        if not non_stop:
            return "STOP"
        best = max(non_stop, key=lambda i: (float(q[i]), -i))
        if "STOP" in actions and q[best] <= self.margin:
            return "STOP"
        return actions[best]


def collect_q(ep, policy, rng, epsilon, config, *, feedback=True, n_step=3):
    env = ep.environment(**config); steps = []; prefixes = []
    while not env.done:
        actions = env.actions(); x = policy.schema.encode(env, actions)
        action = rng.choice(actions) if rng.random() < epsilon else policy.choose(env, actions)
        prefixes.append(dict(recommendation=list(env.recommendation()), cost=0.))
        reward = env.step(action)
        nxt = policy.schema.encode(env) if not env.done else np.empty((0, policy.schema.size), np.float32)
        steps.append(dict(x=x[actions.index(action)].copy(), cost=-reward, nxt=nxt, done=env.done))
    result = env.result()
    before = [ep.judge(p)["utility"] for p in prefixes] if feedback else [0.] * len(steps)
    final = ep.judge(result)["utility"] if feedback else 0.
    after = before[1:] + [final]
    rewards = [v - u - s["cost"] for u, v, s in zip(before, after, steps)]
    returns = list(np.cumsum(rewards[::-1])[::-1])
    replay = []
    for i, s in enumerate(steps):
        end = min(i + n_step, len(steps))
        last = steps[end - 1]
        if s["x"][8] == 1:  # mathematical STOP=0, no regression needed
            continue
        replay.append((s["x"], sum(rewards[i:end]), last["nxt"], last["done"], returns[i]))
    result.update(training_final_utility=final, training_initial_utility=before[0], shaped_return=sum(rewards))
    return replay, result


def train_double_q(train, val, *, seed, epochs, folder, config, rich=True, feedback=True,
                   n_step=3, learning_rate=.0005, updates_per_episode=2):
    if any(e.split != "train" for e in train) or any(e.split != "validation" for e in val):
        raise ValueError("Invalid train/validation partition")
    started = time.perf_counter(); torch.manual_seed(seed); rng = random.Random(seed)
    schema = ObservationSchema.fit(train, rich)
    models = [ActionValue(schema.size), ActionValue(schema.size)]
    targets = copy.deepcopy(models)
    optimizer = torch.optim.Adam([p for m in models for p in m.parameters()], lr=learning_rate)
    initial = [copy.deepcopy(m.state_dict()) for m in models]
    policy = DoubleQPolicy(models, schema)
    replay, history = [], []
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    best, selected, best_epoch, updates, episodes_seen, transitions_seen = None, None, 0, 0, 0, 0
    for epoch in range(epochs + 1):
        losses = []
        if epoch:
            order = list(train); rng.shuffle(order)
            epsilon = max(.1, .8 * (1 - (epoch - 1) / max(1, epochs)))
            for ep in order:
                trans, _ = collect_q(ep, policy, rng, epsilon, config, feedback=feedback, n_step=n_step)
                replay.extend(trans); episodes_seen += 1; transitions_seen += len(trans)
                if len(replay) > 24000: replay = replay[-24000:]
                if len(replay) < 128: continue
                for _ in range(updates_per_episode):
                    batch = rng.sample(replay, 128)
                    x = torch.from_numpy(np.stack([r[0] for r in batch]))
                    y = torch.tensor([r[1] for r in batch], dtype=torch.float32)
                    mc = torch.tensor([r[4] for r in batch], dtype=torch.float32)
                    with torch.no_grad():
                        active = [(i, r[2]) for i, r in enumerate(batch) if not r[3]]
                        if active:
                            xx = torch.from_numpy(np.concatenate([a for _, a in active]))
                            online = torch.stack([m(xx) for m in models]).mean(0)
                            conservative = torch.stack([m(xx) for m in targets]).min(0).values
                            offset = 0
                            for i, nxt in active:
                                j = offset + int(online[offset:offset + len(nxt)].argmax())
                                y[i] += conservative[j]; offset += len(nxt)
                    loss = sum(nn.functional.smooth_l1_loss(m(x), y) + .1 * nn.functional.smooth_l1_loss(m(x), mc) for m in models)
                    optimizer.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_([p for m in models for p in m.parameters()], 5.)
                    optimizer.step(); updates += 1; losses.append(float(loss))
                    with torch.no_grad():
                        for model, target in zip(models, targets):
                            for p, tp in zip(model.parameters(), target.parameters()):
                                tp.mul_(.99).add_(p, alpha=.01)
        metric = summarize(evaluate(val, policy, config=config))
        key = selection_key(metric)
        if best is None or key > best:
            best, selected, best_epoch = key, [copy.deepcopy(m.state_dict()) for m in models], epoch
        history.append(dict(epoch=epoch, validation=metric, updates=updates, episodes_seen=episodes_seen,
                            transitions_seen=transitions_seen, loss=float(np.mean(losses)) if losses else None))
        (folder / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"DoubleQ rich={rich} feedback={feedback} seed={seed} epoch={epoch} ndcg={metric['feasible_ndcg']:.4f} reads={metric['reads']:.3f} updates={updates}", flush=True)
    for m, state in zip(models, selected): m.load_state_dict(state); m.eval()
    choices = []
    for margin in (0., .03, .08):
        metric = summarize(evaluate(val, DoubleQPolicy(models, schema, margin), config=config))
        choices.append((selection_key(metric), margin, metric))
    _, margin, metric = max(choices, key=lambda x: (x[0], -x[1]))
    saved = dict(version="FV-Graph-DoubleQ-1", schema=asdict(schema), state_dict=selected,
                 initial_state=initial, seed=seed, selected_epoch=best_epoch, stop_margin=margin,
                 environment=config, terminal_feedback=feedback, updates=updates, episodes_seen=episodes_seen,
                 transitions_seen=transitions_seen,
                 hyperparameters=dict(epochs=epochs, n_step=n_step, learning_rate=learning_rate,
                                      updates_per_episode=updates_per_episode, mc_weight=.1, target_tau=.01))
    with (folder / "value.pt").open("wb") as f: torch.save(saved, f)
    delta = float(torch.sqrt(sum(((state[k] - init[k]) ** 2).sum() for state, init in zip(selected, initial) for k in state)))
    summary = dict(seed=seed, selected_epoch=best_epoch, stop_margin=margin, updates=updates,
                   episodes_seen=episodes_seen, transitions_seen=transitions_seen, parameter_l2=delta,
                   parameters=sum(p.numel() for m in models for p in m.parameters()),
                   validation=metric, seconds=time.perf_counter() - started, schema=asdict(schema))
    (folder / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return DoubleQPolicy(models, schema, margin), summary


def restore_double_q(saved, untrained=False):
    raw = saved["schema"]
    schema = ObservationSchema(tuple(raw["keys"]), raw["candidates"], raw["rich"])
    states = saved["initial_state"] if untrained else saved["state_dict"]
    models = [ActionValue(schema.size) for _ in states]
    for model, state in zip(models, states):
        model.load_state_dict(state); model.eval()
    return DoubleQPolicy(models, schema, 0. if untrained else saved["stop_margin"])
