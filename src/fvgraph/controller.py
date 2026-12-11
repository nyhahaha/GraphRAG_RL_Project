"""Inference-only controller and opt-in adapter to the original Retriever hook."""
from dataclasses import replace
from .environment import Graph, Environment
from .learning import load_policy


def restrict_graph(graph,allowed):
    if allowed is None:return graph
    valid=set(allowed)&set(graph.sources)
    return Graph({s:v for s,v in graph.sources.items() if s in valid},
                 {t:tuple(s for s in ids if s in valid) for t,ids in graph.postings.items()},
                 graph.neighbors,{q:tuple(s for s in ids if s in valid) for q,ids in graph.retrieval.items()},
                 {s:es for s,es in graph.source_entities.items() if s in valid})


class FeedbackValueController:
    def __init__(self,graph,request_factory,source_loader,checkpoint,config=None,planner=None):
        self.graph,self.request_factory,self.source_loader=graph,request_factory,source_loader
        self.policy,saved=load_policy(checkpoint)
        if planner is not None:
            from .planning import BudgetAwarePolicy
            self.policy=BudgetAwarePolicy.load(planner,value_policy=self.policy)
        self.config={**saved["environment"],**(config or {})}

    def retrieve(self,request,*,allowed_source_ids=None,source_tree=None):
        graph=restrict_graph(self.graph,allowed_source_ids)
        def loader(uid):
            packet=self.source_loader(uid)
            if source_tree is not None and packet.text not in source_tree.get(uid,{}).get("text",""):
                raise ValueError("Evidence text does not belong to this Retriever source tree")
            return packet
        env=Environment(graph,request,loader,**self.config)
        while not env.done:env.step(self.policy.choose(env))
        # No terminal labels/judge are loaded or consulted during inference.
        return env.result()

    def __call__(self,*,query,entities,allowed_chunk_ids=None,max_chunks=5,source_tree=None):
        if max_chunks<=0 or allowed_chunk_ids==set():
            return dict(chunk_ids=[],trace=[],status="empty_source_budget",recommendations=[])
        request=self.request_factory(query,entities)
        if request.query != query:
            raise ValueError("Structured constraints must correspond to the actual query")
        result=self.retrieve(request,allowed_source_ids=allowed_chunk_ids,source_tree=source_tree)
        chosen=set(result["recommendation"])
        sources=sorted({e["source_id"] for e in result["evidence"]
                        if e["candidate"] in chosen and e["status"]=="support"})
        # Do not silently truncate a multi-source certificate to fit a context.
        if len(sources)>max_chunks:
            return dict(chunk_ids=[],trace=result["trace"],status="insufficient_context_budget",recommendations=[],details=result)
        return dict(chunk_ids=sources,trace=result["trace"],status="completed",
                    recommendations=result["recommendation"],details=result)
