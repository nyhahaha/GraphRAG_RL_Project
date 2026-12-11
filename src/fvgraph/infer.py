"""Standalone inference: public index + per-source store + value checkpoint.

No grade files or terminal judge needed. Store packets may be replaced by a
database fetch plus an independently validated extraction service.
"""
import argparse
import json
from pathlib import Path
from .evidence import Condition,Source,Packet,Fact
from .environment import Graph,Request
from .controller import FeedbackValueController


def read_public(path):
    p=json.loads(Path(path).read_text(encoding="utf-8"));rr=p["request"]
    rr["conditions"]=tuple(Condition(**c) for c in rr["conditions"])
    for k in ("seeds","query_keys"):rr[k]=tuple(rr[k])
    sources={s:Source(**{**v,"candidates":tuple(v["candidates"]),"hints":tuple(v["hints"])}) for s,v in p["sources"].items()}
    return Graph(sources,p["postings"],p["neighbors"],p["retrieval"],p["source_entities"]),Request(**rr)


def file_loader(store):
    store=Path(store).resolve();calls=[]
    def load(uid):
        if not uid or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in uid):
            raise ValueError("Unsafe source identifier")
        path=store/(uid+".json")
        raw=json.loads(path.read_text(encoding="utf-8"));calls.append(uid)
        return Packet(raw["source_id"],raw["text"],tuple(Fact(**f) for f in raw["facts"]))
    return load,calls


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--public",type=Path,required=True)
    parser.add_argument("--store",type=Path,required=True);parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--planner",type=Path,help="Optional frozen training-only condition priors")
    args=parser.parse_args()
    import torch
    torch.set_num_threads(1)
    graph,request=read_public(args.public);loader,calls=file_loader(args.store)
    controller=FeedbackValueController(graph,lambda query,entities:request,loader,args.checkpoint,planner=args.planner)
    result=controller.retrieve(request);result["source_callback_ids"]=calls
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(dict(recommendation=result["recommendation"],reads=result["reads"],source_callbacks=len(calls)),ensure_ascii=False))


if __name__=="__main__":main()
