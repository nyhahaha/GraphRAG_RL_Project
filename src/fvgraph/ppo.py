"""PPO retrieval: separate actor/critic, GAE and terminal-only supervision.

No rule policy, planner, pass-rate labels, or privileged fact enters inference.
Potential differences are computed only AFTER complete on-policy trajectories.
"""
import copy
import json
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .learning import evaluate, summarize, selection_key


@dataclass(frozen=True)
class ObservationSchema:
    keys: tuple
    candidates: int
    rich: bool = True

    @classmethod
    def fit(cls, episodes, rich=True):
        if not episodes or any(e.split != "train" for e in episodes):
            raise ValueError("Schema must be fitted on training public metadata only")
        return cls(tuple(sorted({c.key for e in episodes for c in e.request.conditions})),
                   max(len(e.request.candidates) for e in episodes), rich)

    @property
    def size(self):
        return 24 + (len(self.keys) + self.candidates * (8 + 3 * len(self.keys)) if self.rich else 0)

    def encode(self, env, actions=None, base=None):
        actions = env.actions() if actions is None else actions
        base = env.features(actions) if base is None else base
        if not self.rich:
            return base.copy()
        unknown = set(env.ledger.conditions) - set(self.keys)
        if unknown or len(env.request.candidates) > self.candidates:
            raise ValueError("Request outside trained observation schema; retraining required")
        candidates = sorted(env.request.candidates, key=lambda c: (-env.request.candidates[c], c))
        ledger = env.ledger
        catalog = {c: set() for c in candidates}
        unread = {c: 0 for c in candidates}
        for sid, source in env.graph.sources.items():
            for c in source.candidates:
                if c in catalog:
                    catalog[c].add(source.group)
                    unread[c] += sid not in ledger.loaded
        states = {}
        for c in candidates:
            groups = ledger.groups(c)
            evidence = [ledger.evidence(c, k)[0] if k in ledger.conditions else "unknown" for k in self.keys]
            states[c] = [env.request.candidates[c], float(ledger.complete(c)),
                         min(2., len(groups) / env.request.min_groups),
                         min(2., len(catalog[c]) / env.request.min_groups),
                         unread[c] / max(1, len(env.graph.sources))]
            states[c] += [float(s == "support") for s in evidence]
            states[c] += [float(s in ("conflict", "inconsistent")) for s in evidence]
        extra = []
        for action in actions:
            sources = [env.graph.sources[s] for s in env.preview(action)]
            row = [float(k in ledger.conditions and ledger.conditions[k].hard) for k in self.keys]
            for c in candidates:
                linked = [s for s in sources if c in s.candidates]
                row += states[c]
                row += [float(bool(linked)),
                        float(any(s.group not in ledger.groups(c) for s in linked)),
                        len(linked) / max(1, len(sources))]
                row += [float(any(k in s.hints for s in linked)) for k in self.keys]
            row += [0.] * ((self.candidates - len(candidates)) * (8 + 3 * len(self.keys)))
            extra.append(row)
        return np.concatenate([base, np.asarray(extra, dtype=np.float32)], axis=1)


class ActorCritic(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(size, 128), nn.Tanh(), nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.critic = nn.Sequential(nn.Linear(size * 2, 128), nn.Tanh(), nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.normal_(self.actor[-1].weight, std=.01)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, x, mask):
        logits = self.actor(x).squeeze(-1).masked_fill(~mask, -1e9)
        count = mask.sum(1, keepdim=True).clamp_min(1)
        mean = (x * mask.unsqueeze(-1)).sum(1) / count
        maximum = x.masked_fill(~mask.unsqueeze(-1), -1e9).max(1).values
        value = self.critic(torch.cat([mean, maximum], dim=-1)).squeeze(-1)
        return logits, value


class PPOPolicy:
    def __init__(self, model, schema):
        self.model, self.schema = model, schema

    def choose(self, env, actions=None, features=None):
        actions = env.actions() if actions is None else actions
        x = self.schema.encode(env, actions, features)
        with torch.no_grad():
            logits = self.model.actor(torch.from_numpy(x)).squeeze(-1)
        return actions[int(logits.argmax())]


def gae(rewards, values, gamma=1., lam=.95):
    advantages = np.zeros(len(rewards), np.float32)
    last = 0.
    for t in reversed(range(len(rewards))):
        nxt = values[t + 1] if t + 1 < len(values) else 0.
        delta = rewards[t] + gamma * nxt - values[t]
        last = delta + gamma * lam * last
        advantages[t] = last
    return advantages, advantages + np.asarray(values, dtype=np.float32)


def collect_ppo(ep, policy, rng, config, *, feedback=True, dense=True):
    env = ep.environment(**config)
    steps, prefixes = [], []
    while not env.done:
        actions = env.actions()
        x = policy.schema.encode(env, actions)
        with torch.no_grad():
            logits, value = policy.model(torch.from_numpy(x)[None], torch.ones(1, len(actions), dtype=torch.bool))
            logp = logits.log_softmax(-1)[0]
            index = rng.choices(range(len(actions)), weights=logp.exp().tolist())[0]
        before = list(env.recommendation())
        cost = -env.step(actions[index])
        prefixes.append((before, list(env.recommendation())))
        steps.append(dict(x=x, index=index, logp=float(logp[index]), value=float(value[0]), cost=cost))
    # This is the ONLY point where any evaluator may be called.
    result = env.result()
    if feedback:
        potentials = [ep.judge(dict(recommendation=p[0], cost=0.))["utility"] for p in prefixes]
        final = ep.judge(result)["utility"]
    else:
        potentials, final = [0.] * len(steps), 0.
    if dense:
        after = potentials[1:] + [final]
        rewards = [v - u - s["cost"] for u, v, s in zip(potentials, after, steps)]
    else:
        rewards = [-s["cost"] for s in steps]
        rewards[-1] += final - potentials[0]
    advantages, returns = gae(rewards, [s["value"] for s in steps])
    for step, adv, ret, reward in zip(steps, advantages, returns, rewards):
        step.update(advantage=float(adv), target=float(ret), reward=float(reward))
    result.update(training_final_utility=final, training_initial_utility=potentials[0])
    return steps, result


def pack(steps):
    n, m, d = len(steps), max(len(s["x"]) for s in steps), steps[0]["x"].shape[1]
    x, mask = np.zeros((n, m, d), np.float32), np.zeros((n, m), bool)
    for i, s in enumerate(steps):
        x[i, :len(s["x"])], mask[i, :len(s["x"])] = s["x"], True
    return torch.from_numpy(x), torch.from_numpy(mask)


def train_ppo(train, val, *, seed, epochs, folder, config, rich=True, feedback=True, dense=True,
              batch_episodes=24, update_epochs=4, learning_rate=.0003, entropy=.02):
    if any(e.split != "train" for e in train) or any(e.split != "validation" for e in val):
        raise ValueError("Training and selection splits must remain isolated")
    started = time.perf_counter()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    schema = ObservationSchema.fit(train, rich)
    model = ActorCritic(schema.size)
    initial = copy.deepcopy(model.state_dict())
    policy = PPOPolicy(model, schema)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    best, selected, best_epoch = None, None, 0
    history, updates, episodes_seen = [], 0, 0
    for epoch in range(epochs + 1):
        logs = []
        if epoch:
            order = list(train); rng.shuffle(order)
            for start in range(0, len(order), batch_episodes):
                batch = []
                for ep in order[start:start + batch_episodes]:
                    steps, _ = collect_ppo(ep, policy, rng, config, feedback=feedback, dense=dense)
                    batch.extend(steps); episodes_seen += 1
                advantage = torch.tensor([s["advantage"] for s in batch])
                advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
                old_logp = torch.tensor([s["logp"] for s in batch])
                targets = torch.tensor([s["target"] for s in batch])
                indices = torch.tensor([s["index"] for s in batch])
                x, mask = pack(batch)
                # Stored behavior log-probabilities make repeated PPO updates
                # explicit; unlike the original shared actor/value objective.
                for _ in range(update_epochs):
                    order_ids = list(range(len(batch))); rng.shuffle(order_ids)
                    epoch_kl = []
                    for offset in range(0, len(batch), 128):
                        ids = order_ids[offset:offset + 128]
                        logits, values = model(x[ids], mask[ids])
                        dist = torch.distributions.Categorical(logits=logits)
                        new_logp = dist.log_prob(indices[ids])
                        log_ratio = new_logp - old_logp[ids]
                        ratio = log_ratio.exp()
                        actor = -torch.minimum(ratio * advantage[ids], ratio.clamp(.8, 1.2) * advantage[ids]).mean()
                        critic = nn.functional.smooth_l1_loss(values, targets[ids])
                        ent = dist.entropy().mean()
                        coefficient = entropy * (1 - .75 * epoch / max(1, epochs))
                        loss = actor + .5 * critic - coefficient * ent
                        optimizer.zero_grad(); loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), .5); optimizer.step()
                        updates += 1
                        with torch.no_grad():
                            kl = float(((ratio - 1) - log_ratio).mean())
                        logs.append((float(actor), float(critic), float(ent), kl))
                        epoch_kl.append(kl)
                    if np.mean(epoch_kl) > .03:
                        break
        metric = summarize(evaluate(val, policy, config=config))
        key = selection_key(metric)
        if best is None or key > best:
            best, selected, best_epoch = key, copy.deepcopy(model.state_dict()), epoch
        history.append(dict(epoch=epoch, validation=metric, updates=updates, episodes_seen=episodes_seen,
                            losses=np.mean(logs, axis=0).tolist() if logs else None))
        (folder / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        # Save selected model continuously so interrupted long experiments can
        # still be inspected, without ever selecting against test results.
        saved = dict(version="FV-Graph-PPO-1", schema=asdict(schema), state_dict=selected,
                     initial_state=initial, seed=seed, selected_epoch=best_epoch, updates=updates,
                     episodes_seen=episodes_seen, environment=config, terminal_feedback=feedback,
                     hyperparameters=dict(epochs=epochs, batch_episodes=batch_episodes, update_epochs=update_epochs,
                                          learning_rate=learning_rate, entropy=entropy, dense=dense, gamma=1., gae_lambda=.95))
        with (folder / "value.pt").open("wb") as f:
            torch.save(saved, f)
        print(f"PPO rich={rich} feedback={feedback} seed={seed} epoch={epoch} ndcg={metric['feasible_ndcg']:.4f} reads={metric['reads']:.3f} updates={updates}", flush=True)
    model.load_state_dict(selected); model.eval()
    delta = float(torch.sqrt(sum(((selected[k] - initial[k]) ** 2).sum() for k in selected)))
    summary = dict(seed=seed, selected_epoch=best_epoch, updates=updates, episodes_seen=episodes_seen,
                   parameter_l2=delta, validation=history[best_epoch]["validation"], seconds=time.perf_counter() - started,
                   parameters=sum(p.numel() for p in model.parameters()), schema=asdict(schema))
    (folder / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return policy, summary


def restore_ppo(saved, untrained=False):
    raw = saved["schema"]
    schema = ObservationSchema(tuple(raw["keys"]), raw["candidates"], raw["rich"])
    model = ActorCritic(schema.size)
    model.load_state_dict(saved["initial_state"] if untrained else saved["state_dict"])
    model.eval()
    return PPOPolicy(model, schema)
