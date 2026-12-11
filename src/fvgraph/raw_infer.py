"""Raw index + raw source text + natural-language query, without fact files."""
import argparse
import json
from pathlib import Path
from .environment import Graph
from .evidence import Source
from .agent_env import RawRequest
from .agent_runtime import load_agent


def read_index(path,query):
    raw=json.loads(Path(path).read_text(encoding='utf-8'))
    sources={s:Source(**{**v,'candidates':tuple(v['candidates']),'hints':tuple(v['hints'])}) for s,v in raw['sources'].items()}
    graph=Graph(sources,raw['postings'],raw['neighbors'],raw['retrieval'],raw['source_entities'])
    request=RawRequest(query,raw['candidates'],tuple(raw['seeds']),tuple(raw['query_keys']),raw.get('k',2))
    return graph,request


def source_loader(store):
    store=Path(store);calls=[]
    def load(sid):
        if not sid or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in sid):raise ValueError('Unsafe source id')
        raw=json.loads((store/(sid+'.json')).read_text(encoding='utf-8'))
        if raw['source_id']!=sid:raise ValueError('Source identity mismatch')
        calls.append(sid);return raw['text']
    return load,calls


def main():
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True)
    p.add_argument('--store',type=Path,required=True);p.add_argument('--query',required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    import torch
    torch.set_num_threads(1)
    agent,saved=load_agent(args.checkpoint);graph,request=read_index(args.index,args.query)
    loader,calls=source_loader(args.store)
    result=agent.run(graph,request,loader,saved['environment']);result['source_callback_ids']=calls
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(recommendation=result['recommendation'],reads=result['reads'],callbacks=len(calls)),ensure_ascii=False))

if __name__=='__main__':main()
