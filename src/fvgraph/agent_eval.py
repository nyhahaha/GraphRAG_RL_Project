"""Training and audit only: privileged fact annotations never enter policy observations."""

def judge_raw(ep, result):
    """Training/evaluation ONLY: independently verify actual read certificates.
    This function and all original Fact annotations stay outside the agent.
    """
    from .verify import independent_candidates
    from dataclasses import replace
    loaded = result['read_sources']
    verified = set(independent_candidates(ep, loaded))
    return _utility(ep,result,verified)


def _utility(ep,result,verified):
    grades = {c: grade if c in verified else 0 for c, grade in ep.grades.items()}
    # Keep the GLOBAL ideal ranking, penalizing any output without read proof.
    import math
    ranked = result['recommendation']; feasible = {c for c, g in ep.grades.items() if g}
    ideal = sorted(ep.grades.values(), reverse=True)[:ep.request.k]
    denominator = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    numerator = sum((2 ** grades.get(c, 0) - 1) / math.log2(i + 2) for i, c in enumerate(ranked))
    ndcg = numerator / denominator if denominator else float(not ranked)
    hits = len(set(ranked) & feasible & verified)
    false = len(set(ranked) - (feasible & verified)) / max(1, len(ranked))
    recall = hits / min(len(feasible), ep.request.k) if feasible else float(not ranked)
    utility = 2 * ndcg + .5 * recall - 3 * false
    return dict(ndcg=ndcg, recall=recall, false_fraction=false, utility=utility,
                reward=utility-result['cost'], feasible=len(feasible), hits=hits, outputs=len(ranked))


def terminal_values(ep,loaded,actions):
    """TRAIN-only immediate terminal rewards, without future-source reads."""
    from .verify import independent_candidates
    verified=set(independent_candidates(ep,loaded))
    baseline=_utility(ep,dict(recommendation=[],cost=0.),verified)['utility']
    values=[]
    for action in actions:
        if action=='ANSWER':values.append(0.)
        elif action.startswith('SUBMIT:'):
            ranked=action[7:].split(',')
            values.append(_utility(ep,dict(recommendation=ranked,cost=0.),verified)['utility']-baseline)
        else:values.append(float('nan'))
    return values


def candidate_labels(ep, loaded):
    """Actual-prefix certificate annotations for auxiliary TRAIN losses only."""
    from .evidence import Ledger
    ledger = Ledger(ep.request.candidates, ep.request.conditions, min_groups=ep.request.min_groups)
    for sid in loaded: ledger.add(ep.graph.sources[sid], ep.packets[sid])
    return {c: 1 if ledger.complete(c) else 2 if ledger.conflict_fraction(c) else 0 for c in ep.request.candidates}
