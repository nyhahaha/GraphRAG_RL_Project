"""Post-freeze analysis; no model selection or parameter updates.

Parent-corpus cluster bootstrap accounts for related goal variants.
"""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np


def rows(folder,split,name):
    with gzip.open(folder/f'{split}_{name}.jsonl.gz','rt',encoding='utf-8') as h:return [json.loads(s) for s in h]


def compare(folder,split,names_a,names_b):
    a=[rows(folder,split,n) for n in names_a];b=[rows(folder,split,n) for n in names_b]
    ids=[r['request_id'] for r in a[0]]
    assert all([r['request_id'] for r in rr]==ids for rr in a+b)
    parent=[s.rsplit('-goal',1)[0] for s in ids];parents=sorted(set(parent))
    result={}
    for metric in ('ndcg','reads','cost'):
        def values(all_rows):
            return np.mean([[r['metrics'][metric] if metric=='ndcg' else r[metric] for r in rr] for rr in all_rows],axis=0)
        delta=values(a)-values(b)
        active=np.array([r['metrics']['feasible']>0 for r in a[0]]) if metric=='ndcg' else np.ones(len(ids),bool)
        sums=[];counts=[]
        for p in parents:
            keep=np.array([v==p for v in parent])&active
            sums.append(float(delta[keep].sum()));counts.append(int(keep.sum()))
        sums=np.asarray(sums);counts=np.asarray(counts)
        rng=np.random.default_rng(20261211);sample=rng.integers(len(parents),size=(2000,len(parents)))
        denom=counts[sample].sum(1);estimates=sums[sample].sum(1)/np.maximum(1,denom)
        result[metric]=dict(mean=float(delta[active].mean()),ci95=[float(v) for v in np.quantile(estimates,[.025,.975])],
                            cases=int(active.sum()),parent_clusters=len(parents))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--comparison',type=Path,required=True);args=p.parse_args()
    folder=args.comparison.resolve();report=json.loads((folder/'comparison.json').read_text(encoding='utf-8'))
    out={'note':'Post-freeze descriptive analysis. Cluster resampling by parent corpus, not independent goal rows. Confidence intervals condition on trained seeds.',
         'deployment':report['deployment'],'splits':{}}
    for split in report['splits']:
        groups=report['groups'];chosen=report['chosen'];deployment=report['deployment']
        one={'family_vs_fixed_reader':compare(folder,split,groups[chosen],groups['fixed_pairs_same_reader']),
             'family_vs_shuffled_query':compare(folder,split,groups[chosen],groups['shuffled_query']),
             'same_seed_no_mc_vs_mc':compare(folder,split,['pooling_seed7'],['mc_control_seed7'])}
        if deployment.startswith(chosen+'_seed'):
            seed=deployment.rsplit('seed',1)[1]
            one['deployment_vs_same_reader']=compare(folder,split,[deployment],[f'fixed_pairs_seed{seed}'])
        out['splits'][split]=one
    (folder/'cluster_analysis.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out['splits']['fresh_varied_goal'],indent=2))


if __name__=='__main__':main()
