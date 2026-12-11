"""Budgeted graph search whose recommendation depends on observed evidence.

No gold labels, reference head, source text or evidence annotations belong in
GraphView. Source content is available exclusively through the read callback.
The initial implementation solves verified top-1 evidence discovery, NOT full
industrial feasibility or general Bayesian optimal graph planning.
"""
from dataclasses import dataclass
from typing import Mapping, Tuple, Callable
import math


@dataclass(frozen=True)
class Finding:
    constraint: str
    status: str  # support / conflict / unknown
    start: int = 0
    end: int = 0


@dataclass(frozen=True)
class ReadResult:
    source_id: str
    text: str
    findings: Tuple[Finding, ...]


@dataclass(frozen=True)
class GraphView:
    titles: Mapping[str, str]
    postings: Mapping[str, Tuple[str, ...]]
    neighbors: Mapping[str, Tuple[str, ...]]
    coarse_order: Tuple[str, ...]
    seeds: Tuple[str, ...]
    # Predicted probability of ALL required evidence being supported after a
    # read. It is a joint classifier, not a product of constraint probabilities.
    prior: Mapping[str, float]

    def __post_init__(self):
        ids = set(self.titles)
        if set(self.coarse_order) != ids or len(self.coarse_order) != len(ids):
            raise ValueError("coarse_order must contain every source exactly once")
        if set(self.prior) != ids:
            raise ValueError("Missing source prior")
        if any(not math.isfinite(p) or not 0 <= p <= 1 for p in self.prior.values()):
            raise ValueError("Invalid evidence probability")
        if any(not set(v) <= ids for v in self.postings.values()):
            raise ValueError("Unknown source in postings")
        if not set(self.seeds) <= set(self.postings):
            raise ValueError("Unknown seed")


class Search:
    def __init__(self, view: GraphView, constraints, loader: Callable,
                 *, budget=8, batch=2):
        if budget < 1 or batch < 1:
            raise ValueError("budget and batch must be positive")
        self.view, self.constraints, self.loader = view, tuple(constraints), loader
        if not self.constraints or len(set(self.constraints)) != len(self.constraints):
            raise ValueError("Nonempty distinct constraints required")
        self.budget, self.batch = budget, batch
        self.order = {s: i for i, s in enumerate(view.coarse_order)}
        self.frontier = set(view.seeds)
        self.expanded, self.observed = set(), {}
        self.trace, self.reads, self.chars, self.done = [], 0, 0, False

    def sources(self, action):
        if action == "STOP":
            return ()
        if action.startswith("DOC:"):
            uid = action[4:]
            return (uid,) if uid in self.view.titles and uid not in self.observed else ()
        term = action[4:]
        unseen = [s for s in self.view.postings.get(term, ()) if s not in self.observed]
        return tuple(sorted(unseen, key=self.order.get)[:min(self.batch, self.budget-self.reads)])

    def actions(self):
        if self.done:
            return ()
        if self.reads >= self.budget:
            return ("STOP",)
        actions = ["STOP"]
        actions.extend("ENT:"+t for t in sorted(self.frontier-self.expanded)
                       if self.sources("ENT:"+t))
        # All indexed title IDs are legal direct retrieval actions. This strong
        # restart means the graph must prove its value against direct selection.
        actions.extend("DOC:"+s for s in self.view.coarse_order if s not in self.observed)
        return tuple(actions)

    def supported(self):
        return tuple(s for s, result in self.observed.items()
                     if all(f.status == "support" for f in result.findings))

    def recommend(self):
        verified = self.supported()
        return min(verified, key=self.order.get) if verified else None

    def risk(self):
        # Loss of missing a fully evidence-supported top-1 choice. Unknown is
        # NOT a technical conflict. Abstention has loss 1 in this pilot task.
        return float(not self.supported())

    def expected_gain(self, action, *, independent=True):
        if action == "STOP" or self.risk() == 0:
            return 0.
        probs = [self.view.prior[s] for s in self.sources(action)]
        if independent:
            return 1-math.prod(1-p for p in probs)
        # A conservative lower bound on the union probability, without
        # independence. Actual empirical calibration is reported separately.
        return max(probs, default=0.)

    def step(self, action):
        if action not in self.actions():
            raise ValueError("Action outside current legal frontier")
        before = self.risk()
        ids = self.sources(action)
        prediction = self.expected_gain(action)
        if action == "STOP":
            self.done = True
        else:
            pending = []
            for uid in ids:
                result = self.loader(uid)
                if not isinstance(result, ReadResult) or result.source_id != uid or not result.text.strip():
                    raise ValueError("Invalid source callback result")
                found = {f.constraint: f for f in result.findings}
                if len(found) != len(result.findings) or set(found) != set(self.constraints):
                    raise ValueError("Callback must return every constraint exactly once")
                for f in result.findings:
                    if f.status not in ("support", "conflict", "unknown"):
                        raise ValueError("Invalid evidence status")
                    if f.status != "unknown" and not (0 <= f.start < f.end <= len(result.text)):
                        raise ValueError("Supported/conflicting claims need an exact source span")
                pending.append((uid, result))
            # Commit only after the whole action validates. Duplicate reads are
            # never requested during a successful run. A callback error aborts.
            for uid, result in pending:
                self.observed[uid] = result
                self.reads += 1
                self.chars += len(result.text)
            if action.startswith("ENT:"):
                term = action[4:]
                self.expanded.add(term)
                self.frontier.update(t for t in self.view.neighbors.get(term, ())
                                     if t in self.view.postings)
        self.trace.append(dict(action=action, source_ids=list(ids), reads=self.reads,
                               chars=self.chars, risk_before=before, risk_after=self.risk(),
                               predicted_gain=prediction, recommendation=self.recommend(),
                               findings={s: [vars(f) for f in self.observed[s].findings] for s in ids}))


def choose(search, method="decision_value", *, cost=.03, independent=True):
    actions = search.actions()
    if search.risk() == 0 or actions == ("STOP",):
        return "STOP"
    choices = [a for a in actions if a != "STOP"]
    if not choices:
        return "STOP"
    if method == "topic_dense":
        return next(a for a in choices if a.startswith("DOC:"))
    if method == "direct_prior":
        choices = [a for a in choices if a.startswith("DOC:")]
    elif method == "graph_coverage":
        def coverage(a):
            ids = search.sources(a)
            return (len(ids), -sum(search.order[s] for s in ids), a)
        return max(choices, key=coverage)
    elif method != "decision_value":
        raise ValueError(method)
    # No discounted lookahead or learned RL policy is claimed in this version.
    def value(a):
        ids = search.sources(a)
        gain = search.expected_gain(a, independent=independent)
        return (gain-cost*len(ids), gain/max(1, len(ids)), -len(ids), a)
    best = max(choices, key=value)
    return best if value(best)[0] > 0 else "STOP"


def run(view, constraints, loader, method="decision_value", *, budget=8,
        batch=2, cost=.03, independent=True):
    search = Search(view, constraints, loader, budget=budget, batch=batch)
    while not search.done:
        search.step(choose(search, method, cost=cost, independent=independent))
    return search
