"""Raw-text tool environment. No Condition, Fact, Ledger or evaluator here.

The agent, rather than a fixed recommender, selects and orders its output.
Raw source metadata binds citations; final correctness is assessed separately.
"""
from dataclasses import dataclass
from typing import Mapping, Tuple


@dataclass(frozen=True)
class RawRequest:
    query: str
    candidates: Mapping[str, float]
    seeds: Tuple[str, ...]
    query_keys: Tuple[str, ...]
    k: int = 2


KINDS = ("ANSWER", "READ", "EXPAND", "SEARCH", "SUBMIT")


class RawEnvironment:
    def __init__(self, graph, request, loader, *, max_reads=6, max_steps=18, max_lookups=8,
                 page_size=2, read_cost=.025, lookup_cost=.008, min_reads=1, max_entity_actions=16):
        if min(max_reads, max_steps, page_size) < 1 or not 0 <= min_reads <= max_reads:
            raise ValueError("Invalid tool budget")
        if request.k not in (1,2) or not request.query_keys or any(q not in graph.retrieval for q in request.query_keys):
            raise ValueError("Invalid raw request")
        self.graph, self.request, self.loader = graph, request, loader
        self.max_reads, self.max_steps, self.max_lookups = max_reads, max_steps, max_lookups
        self.page_size, self.read_cost, self.lookup_cost = page_size, read_cost, lookup_cost
        self.min_reads, self.max_entity_actions = min_reads, max_entity_actions
        self.visible = set(graph.retrieval[request.query_keys[0]][:page_size])
        self.entities, self.expanded = set(request.seeds), set()
        self.texts, self.selected, self.trace = {}, [], []
        self.reads = self.lookups = self.steps = self.chars = 0
        self.total_cost = 0.
        self.done = False

    def preview(self, action):
        kind, _, key = action.partition(":")
        if kind == "READ": return (key,)
        if kind == "EXPAND":
            ids = [s for s in self.graph.postings.get(key, ()) if s not in self.visible]
            return tuple(sorted(ids, key=lambda s: (-self.graph.sources[s].relevance, s))[:self.page_size])
        if kind == "SEARCH": return tuple(s for s in self.graph.retrieval[key] if s not in self.visible)[:self.page_size]
        return ()

    def actions(self):
        if self.done: return ()
        out = []
        if self.reads >= self.min_reads: out.append("ANSWER")
        if self.reads < self.max_reads:
            out.extend("READ:" + s for s in sorted(self.visible - self.texts.keys()))
            if self.lookups < self.max_lookups:
                entities = [e for e in sorted(self.entities) if self.preview("EXPAND:" + e)
                            or (e not in self.expanded and set(self.graph.neighbors.get(e, ())) - self.entities)]
                out.extend("EXPAND:" + e for e in entities[:self.max_entity_actions])
                out.extend("SEARCH:" + q for q in self.request.query_keys if self.preview("SEARCH:" + q))
        if self.reads >= self.min_reads:
            from itertools import permutations
            for size in range(1,min(self.request.k,2)+1):
                out.extend('SUBMIT:'+','.join(cs) for cs in permutations(sorted(self.request.candidates),size))
        return tuple(out or ["ANSWER"])

    def step(self, action):
        if action not in self.actions(): raise ValueError("Illegal raw-agent action")
        kind, _, key = action.partition(":"); cost = 0.
        before = list(self.selected); revealed = self.preview(action)
        if kind == "READ":
            text = self.loader(key)
            if not isinstance(text, str) or not text.strip(): raise ValueError("Raw loader must return nonempty text")
            self.texts[key] = text; self.reads += 1; self.chars += len(text)
            self.entities.update(self.graph.source_entities.get(key, ())); cost = self.read_cost
        elif kind in ("SEARCH", "EXPAND"):
            self.visible.update(revealed); self.lookups += 1; cost = self.lookup_cost
            if kind == "EXPAND":
                self.expanded.add(key); self.entities.update(self.graph.neighbors.get(key, ()))
        elif kind == "SUBMIT": self.selected=key.split(',');self.done=True
        elif kind == "ANSWER": self.done = True
        self.steps += 1; self.total_cost += cost
        if self.steps >= self.max_steps: self.done = True
        self.trace.append(dict(action=action, read_sources=sorted(self.texts), revealed=list(revealed),
                               recommendation_before=before, recommendation_after=list(self.selected),
                               reads=self.reads, lookups=self.lookups, cost=cost))
        return -cost

    def prefix(self):
        return dict(recommendation=list(self.selected), read_sources=sorted(self.texts), cost=self.total_cost)

    def result(self):
        if not self.done: raise ValueError("Agent has not finished")
        citations = {c: [dict(source_id=s, group=self.graph.sources[s].group, text=text)
                          for s, text in self.texts.items() if c in self.graph.sources[s].candidates]
                     for c in self.selected}
        if self.selected:
            answer = "\n".join(f"推荐 {i + 1}: {c}\n" + "\n".join(f"[{e['source_id']}] {e['text'].strip()}" for e in citations[c])
                               for i, c in enumerate(self.selected))
        else: answer = "在本次检索预算内，未提交候选推荐。"
        return dict(**self.prefix(), query=self.request.query, answer=answer, citations=citations,
                    reads=self.reads, lookups=self.lookups, steps=self.steps, chars=self.chars, trace=self.trace)

