"""Public retrieval environment; terminal judges never enter this object."""
from dataclasses import dataclass
from typing import Mapping, Tuple
import numpy as np
from .evidence import Source, Condition, Ledger


@dataclass(frozen=True)
class Graph:
    sources: Mapping[str, Source]
    postings: Mapping[str, Tuple[str, ...]]
    neighbors: Mapping[str, Tuple[str, ...]]
    retrieval: Mapping[str, Tuple[str, ...]]
    source_entities: Mapping[str, Tuple[str, ...]]


@dataclass(frozen=True)
class Request:
    id: str
    query: str
    candidates: Mapping[str, float]  # public preference/coarse utility; not gold relevance
    conditions: Tuple[Condition, ...]
    seeds: Tuple[str, ...]
    query_keys: Tuple[str, ...]
    k: int = 2
    min_groups: int = 2


FEATURES = ("bias","step_fraction","read_fraction","lookup_fraction","result_fraction",
            "max_support","max_conflict","mean_support","stop","read","expand","search",
            "relevance","hint_coverage","missing_hint_coverage","candidate_preference",
            "candidate_progress","candidate_conflict","new_group","source_fraction",
            "neighbor_fraction","optimistic_completion","best_result_preference","remaining_slots")


class Environment:
    def __init__(self, graph, request, loader, *, max_reads=6, max_steps=14, max_lookups=6,
                 page_size=2, read_cost=.025, lookup_cost=.008, min_reads=1,max_entity_actions=16):
        if min(max_reads,max_steps,max_lookups,page_size) < 1 or min_reads < 0 or min_reads > max_reads:
            raise ValueError("Invalid retrieval budget")
        if request.k < 1 or not request.query_keys:
            raise ValueError("Missing query interface or output slots")
        if not all(q in graph.retrieval for q in request.query_keys):
            raise ValueError("Unknown retrieval query")
        if any(not set(ids) <= set(graph.sources) for ids in graph.postings.values()):
            raise ValueError("Graph posting references absent source")
        self.graph, self.request, self.loader = graph, request, loader
        self.max_reads,self.max_steps,self.max_lookups=max_reads,max_steps,max_lookups
        self.page_size,self.read_cost,self.lookup_cost,self.min_reads=page_size,read_cost,lookup_cost,min_reads
        self.max_entity_actions=max_entity_actions
        self.ledger=Ledger(request.candidates,request.conditions,min_groups=request.min_groups)
        self.visible=set(graph.retrieval[request.query_keys[0]][:page_size])
        self.entities=set(request.seeds);self.expanded=set();self.queried=set()
        self.reads=self.steps=self.lookups=self.chars=0
        self.done=False;self.trace=[];self.packets={};self.total_cost=0.

    def recommendation(self):
        complete=[c for c in self.request.candidates if self.ledger.complete(c)]
        return sorted(complete,key=lambda c:(-self.request.candidates[c],c))[:self.request.k]

    def preview(self, action):
        kind, _, key=action.partition(":")
        if kind=="READ":return (key,)
        if kind=="EXPAND":
            unseen=[s for s in self.graph.postings.get(key,()) if s not in self.visible]
            return tuple(sorted(unseen,key=lambda s:(-self.graph.sources[s].relevance,s))[:self.page_size])
        if kind=="SEARCH":return tuple(s for s in self.graph.retrieval[key] if s not in self.visible)[:self.page_size]
        return ()

    def actions(self):
        if self.done:return ()
        if self.steps>=self.max_steps:return ("STOP",)
        out=[]
        if self.reads<self.max_reads:
            out.extend("READ:"+s for s in sorted(self.visible-self.ledger.loaded))
        if self.lookups<self.max_lookups and self.reads<self.max_reads:
            entities=[e for e in sorted(self.entities)
                      if self.preview("EXPAND:"+e) or (e not in self.expanded and set(self.graph.neighbors.get(e,()))-self.entities)]
            def priority(e):
                ids=self.preview("EXPAND:"+e)
                progress=max((self.ledger.support_fraction(c) for s in ids for c in self.graph.sources[s].candidates if c in self.request.candidates),default=0.)
                return (progress+max((self.graph.sources[s].relevance for s in ids),default=0.),e)
            entities=sorted(entities,key=priority,reverse=True)[:self.max_entity_actions]
            out.extend("EXPAND:"+e for e in entities)
            out.extend("SEARCH:"+q for q in self.request.query_keys if self.preview("SEARCH:"+q))
        # Minimum one real read prevents an uncalibrated zero-read rejection.
        # This is an engineering floor, NOT a semantic recall guarantee.
        if self.reads>=self.min_reads or not out:out.insert(0,"STOP")
        return tuple(out)

    def features(self, actions=None):
        actions=self.actions() if actions is None else actions
        r=self.request;keys=set(self.ledger.conditions);rec=self.recommendation()
        supports=[self.ledger.support_fraction(c) for c in r.candidates]
        conflicts=[self.ledger.conflict_fraction(c) for c in r.candidates]
        state=[1.,self.steps/self.max_steps,self.reads/self.max_reads,self.lookups/self.max_lookups,
               len(rec)/r.k,max(supports),max(conflicts),float(np.mean(supports))]
        rows=[]
        for action in actions:
            kind=action.partition(":")[0];ids=self.preview(action)
            sources=[self.graph.sources[s] for s in ids]
            relevant=[(s,c) for s in sources for c in s.candidates if c in r.candidates]
            hints=set().union(*(set(s.hints) for s in sources)) if sources else set()
            progress=max((self.ledger.support_fraction(c) for _,c in relevant),default=0.)
            missing=max((len((set(s.hints)&keys)-{k for k in keys if self.ledger.evidence(c,k)[0]=="support"})/len(keys) for s,c in relevant),default=0.)
            optimistic=max((float(all(self.ledger.evidence(c,k)[0]=="support" or k in s.hints for k in keys)) for s,c in relevant),default=0.)
            newgroups=max((float(s.group not in self.ledger.groups(c)) for s,c in relevant),default=0.)
            neighbors=self.graph.neighbors.get(action[7:],()) if kind=="EXPAND" else ()
            rows.append(state+[float(kind=="STOP"),float(kind=="READ"),float(kind=="EXPAND"),float(kind=="SEARCH"),
                        max((s.relevance for s in sources),default=0.),len(hints&keys)/len(keys),missing,
                        max((r.candidates[c] for _,c in relevant),default=0.),progress,
                        max((self.ledger.conflict_fraction(c) for _,c in relevant),default=0.),newgroups,
                        min(1.,len(ids)/self.page_size),min(1.,len(neighbors)/12),optimistic,
                        max((r.candidates[c] for c in rec),default=0.),1-min(1.,len(rec)/r.k)])
        return np.asarray(rows,dtype=np.float32)

    def step(self, action):
        if action not in self.actions():raise ValueError("Illegal action")
        ids=self.preview(action);kind,_,key=action.partition(":")
        cost=0.;before=self.recommendation()
        if kind=="READ":
            packet=self.loader(key)
            self.ledger.add(self.graph.sources[key],packet)
            self.packets[key]=packet;self.reads+=1;self.chars+=len(packet.text)
            self.entities.update(self.graph.source_entities.get(key,()))
            cost=self.read_cost
        elif kind in ("SEARCH","EXPAND"):
            self.visible.update(ids);self.lookups+=1;cost=self.lookup_cost
            if kind=="SEARCH":self.queried.add(key)
            else:
                self.expanded.add(key);self.entities.update(self.graph.neighbors.get(key,()))
        elif kind=="STOP":self.done=True
        self.steps+=1;self.total_cost+=cost
        if self.steps>=self.max_steps:self.done=True
        self.trace.append(dict(action=action,read_sources=sorted(self.ledger.loaded),revealed=list(ids),
                               recommendation_before=before,recommendation_after=self.recommendation(),
                               reads=self.reads,lookups=self.lookups,cost=cost,chars=self.chars,
                               evidence=self.ledger.summary()))
        return -cost

    def result(self):
        if not self.done:raise ValueError("Final output requested before termination")
        return dict(request_id=self.request.id,recommendation=self.recommendation(),
                    evidence=self.ledger.entries,states=self.ledger.summary(),trace=self.trace,
                    reads=self.reads,lookups=self.lookups,steps=self.steps,chars=self.chars,cost=self.total_cost)
