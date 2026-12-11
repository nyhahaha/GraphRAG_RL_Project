"""Query-dependent tasks: same documents can require different answers.

Variants stay in the parent corpus split. This is synthetic mechanism testing,
not a real-language understanding or industrial recommendation benchmark.
"""
from dataclasses import replace


def vary_goals(episodes,holdout=False):
    from .verify import independent_candidates
    variants=[]
    for i,ep in enumerate(episodes):
        for variant in range(3):
            conditions=list(ep.request.conditions)
            if variant==1:
                conditions=[replace(c,target=325 if holdout else 300) if c.key=='strength' else c for c in conditions]
            elif variant==2:
                which=i%3
                conditions=[replace(c,target=(675 if holdout else 700)) if which==0 and c.key=='strength'
                            else replace(c,target=(155 if holdout else 150)) if which==1 and c.key=='temperature'
                            else replace(c,target='alloy_B') if which==2 and c.key=='material' else c for c in conditions]
            req=replace(ep.request,id=ep.request.id+f'-goal{variant}',conditions=tuple(conditions))
            varied=replace(ep,request=req,grades={})
            feasible=set(independent_candidates(varied,varied.packets))
            varied.grades={c:(3 if req.candidates[c]>=.9 else 2) if c in feasible else 0 for c in req.candidates}
            variants.append(varied)
    return variants


def template_schedule(episodes,templates=(4,5,7),seed=20261211):
    """Counterbalance wording inside each source-family/goal stratum.
    Uses public task IDs/families, never grades or source facts.
    """
    import random
    from collections import defaultdict
    strata=defaultdict(list)
    for i,ep in enumerate(episodes):
        goal=ep.request.id.rsplit('-goal',1)[-1] if '-goal' in ep.request.id else 'base'
        strata[ep.family,goal].append(i)
    rng=random.Random(seed);schedule=[templates[0]]*len(episodes)
    for ids in strata.values():
        rng.shuffle(ids);offset=rng.randrange(len(templates))
        for j,i in enumerate(ids):schedule[i]=templates[(j+offset)%len(templates)]
    return schedule


from .agent_env import RawRequest, RawEnvironment

def raw_request(ep, template=0):
    """Dataset adapter, NOT an inference parser. Agent receives the resulting
    text only. Template choices never depend on grades or source outcomes.
    """
    if ep.family == "real_author_weak": raise ValueError("Raw benchmark currently supports synthetic numerical tasks only")
    c = {x.key: x for x in ep.request.conditions}
    material, temp, strength = c['material'].target, c['temperature'].target, c['strength'].target
    prompts = [
        f"Find {ep.request.k} candidates for material {material}, temperature at most {temp} C, strength at least {strength} MPa. Cite independent source groups.",
        f"Recommend up to {ep.request.k} options. Required material: {material}. Maximum temperature: {temp} C. Minimum strength: {strength} MPa. Provide independent evidence.",
        f"Need {ep.request.k} recommendations with strength >= {strength} MPa and temperature <= {temp} C for {material}; use original evidence from different groups.",
        f"Select {ep.request.k} suitable candidates: {material}, temperature no higher than {temp} C, strength no lower than {strength} MPa. Include source citations.",
        f"Which {ep.request.k} candidates meet material {material}, temperature <= {temp} C and strength >= {strength} MPa? Give evidence from independent groups.",
        f"Return at most {ep.request.k} candidates backed by separate sources, requiring {material} material, at least {strength} MPa strength and at most {temp} C temperature.",
        f"请推荐{ep.request.k}个候选，材料为{material}，温度不超过{temp} C，强度不低于{strength} MPa。请提供独立来源的原文证据。",
        f"哪些候选适用于{material}，并满足强度至少{strength} MPa、温度至多{temp} C？最多给出{ep.request.k}个推荐并引用不同来源。"
    ]
    return RawRequest(prompts[template % len(prompts)], ep.request.candidates, ep.request.seeds, ep.request.query_keys, ep.request.k)


def environment_for(ep, config, template=0):
    return RawEnvironment(ep.graph, raw_request(ep, template), lambda sid: ep.packets[sid].text, **config)

