"""Budget-aware evidence scheduling, optionally using a frozen FV model.

Condition pass rates are fitted on TRAIN annotations only. Public hints rank
reads; they never prove a condition or justify rejecting a candidate. Known
hard conflicts are irreversible under Ledger's append-only evidence semantics.
"""
import json
import math
from pathlib import Path
from .evidence import classify


class BudgetAwarePolicy:
    def __init__(self, pass_rates=None, value_policy=None):
        self.pass_rates = dict(pass_rates or {})
        self.value_policy = value_policy

    @classmethod
    def fit(cls, episodes, value_policy=None):
        counts = {}
        for ep in episodes:
            if ep.split != "train":
                raise ValueError("Condition priors must use training episodes only")
            conditions = {c.key: c for c in ep.request.conditions}
            seen = set()
            for sid, packet in ep.packets.items():
                for fact in packet.facts:
                    status = classify(conditions[fact.key], fact, packet.text)
                    token = (fact.candidate, fact.key, ep.graph.sources[sid].group, status)
                    if token in seen or status not in ("support", "conflict"):
                        continue
                    seen.add(token)
                    row = counts.setdefault(fact.key, [1., 2.])  # Beta(1,1)
                    row[0] += status == "support"
                    row[1] += 1
        return cls({k: yes / total for k, (yes, total) in counts.items()}, value_policy)

    def save(self, path):
        Path(path).write_text(json.dumps({"version": 1, "pass_rates": self.pass_rates},
                                         indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path, value_policy=None):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw["version"] != 1:
            raise ValueError("Unknown planner schema")
        return cls(raw["pass_rates"], value_policy)

    def choose(self, env, actions=None, features=None):
        actions = env.actions() if actions is None else actions
        if actions == ("STOP",):
            return "STOP"
        hard = {c.key for c in env.request.conditions if c.hard}
        ledger = env.ledger
        viable = []
        # Source group counts use the declared public catalog, not hints/facts.
        catalog_groups = {c: set() for c in env.request.candidates}
        for source in env.graph.sources.values():
            for c in source.candidates:
                if c in catalog_groups:
                    catalog_groups[c].add(source.group)
        for c in env.request.candidates:
            if (not any(ledger.evidence(c, k)[0] in ("conflict", "inconsistent") for k in hard)
                    and len(catalog_groups[c]) >= env.request.min_groups):
                viable.append(c)
        viable.sort(key=lambda c: (-env.request.candidates[c], c))
        rec = env.recommendation()
        # Stop only if all still-possible higher-ranked candidates are settled.
        if "STOP" in actions and (not viable or rec == viable[:env.request.k]):
            return "STOP"
        target = set(viable)
        if len(rec) >= env.request.k:
            cutoff = viable.index(rec[-1])
            target = set(viable[:cutoff + 1]) - set(rec)
        else:
            target -= set(rec)

        def source_score(sid):
            source = env.graph.sources[sid]
            scores = []
            for c in source.candidates:
                if c not in target:
                    continue
                missing = {k for k in hard if ledger.evidence(c, k)[0] != "support"}
                hinted = missing & set(source.hints)
                new_group = source.group not in ledger.groups(c)
                progress = sum(ledger.evidence(c, k)[0] == "support" for k in hard)
                # First test likely deal-breakers; then finish promising partial
                # certificates before opening another candidate. Hints may omit
                # facts, so unhinted sources retain a nonzero exploration score.
                rejection = sum(1 - self.pass_rates.get(k, .5) for k in hinted)
                gain = 2 * rejection + .05 * len(hinted) + .02 * new_group
                if not hinted and not new_group:
                    gain = .001
                scores.append(2 * progress + env.request.candidates[c] + gain)
            return max(scores, default=0.)

        scores = []
        q = None
        if self.value_policy is not None:
            _, q = self.value_policy.values(env, actions, features)
        for i, action in enumerate(actions):
            if action == "STOP":
                continue
            ids = env.preview(action)
            benefit = max((source_score(s) for s in ids), default=0.)
            # Empty graph expansion may reveal a bridge. Keep it available even
            # when the immediate preview has no sources.
            if action.startswith("READ:"):
                score = benefit
            else:
                score = .9 * benefit - env.lookup_cost / max(env.read_cost, 1e-9)
                if not ids:
                    score = -.5
            if q is not None:
                score += .01 * math.tanh(float(q[i]))
            scores.append((score, -i, action))
        if not scores:
            return "STOP"
        return max(scores)[2]
