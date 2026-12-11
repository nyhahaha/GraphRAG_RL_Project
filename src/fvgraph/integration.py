"""Export a grade-free inference demo and exercise the original Retriever hook."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import torch
from .dataset import load_dataset,serialize
from .controller import FeedbackValueController
from .infer import file_loader
from .experiment import dump


def export_episode(ep,folder):
    folder.mkdir(parents=True,exist_ok=True)
    public,_=serialize(ep);dump(folder/"public.json",public)
    store=folder/"sources";store.mkdir(exist_ok=True)
    for uid,packet in ep.packets.items():dump(store/(uid+".json"),asdict(packet))
    return store


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2]);args=parser.parse_args();torch.set_num_threads(1)
    root=args.root;base=root/"iterations/iteration05_feedback_value";out=base/"reports"
    episodes=load_dataset(base/"data");checkpoint=out/"seed7/value.pt"
    candidates=[e for e in episodes if e.split=="train" and any(e.grades.values())]
    chosen=next(e for e in candidates if e.family=="bridge")
    folder=base/"inference_demo";export_episode(chosen,folder)
    # Fresh Python process uses only public metadata, per-source files and the
    # checkpoint. No private.jsonl, full judgments, or training history input.
    proc=subprocess.run([sys.executable,"-m","fvgraph.infer","--public",str(folder/"public.json"),"--store",str(folder/"sources"),
                         "--checkpoint",str(checkpoint),"--output",str(folder/"result.json")],capture_output=True,text=True,encoding="utf-8")
    if proc.returncode:raise RuntimeError(proc.stderr)
    isolated=json.loads((folder/"result.json").read_text(encoding="utf-8"))
    assert len(isolated["source_callback_ids"])==len(set(isolated["source_callback_ids"]))==isolated["reads"]
    assert "metrics" not in isolated and "grades" not in isolated
    sys.path.insert(0,str(root/"tests"));from load_retriever import load_retriever
    Retriever=load_retriever(root/"working_copy/e2graphrag3/query.py")
    records=[];rawtrees={}
    real=[e for e in candidates if e.family=="real_author_weak"][:8]
    for ep in real:
        case_folder=base/"integration_sources"/ep.request.id
        store=export_episode(ep,case_folder);loader,calls=file_loader(store)
        request=ep.request
        controller=FeedbackValueController(ep.graph,lambda q,entities,request=request:request,loader,checkpoint)
        cacheid=request.id.split("-")[1]
        if cacheid not in rawtrees:rawtrees[cacheid]=json.loads((root/"data/real_graphs"/cacheid/"tree.json").read_text(encoding="utf-8"))
        retriever=Retriever.__new__(Retriever);retriever.cache_tree=rawtrees[cacheid]
        retriever.nlp=SimpleNamespace(naive_extract_graph=lambda q,request=request:{"nouns":list(request.seeds)})
        captured=[]
        def hook(**kwargs):
            result=controller(**kwargs);captured.append(result);return result
        result=retriever.query(request.query,policy_controller=hook,max_chunk_setting=6)
        payload=captured[0];ids=payload["chunk_ids"]
        assert all(f"[Source: {uid}]" in result["chunks"] for uid in ids)
        assert len(calls)==len(set(calls))
        assert all(uid in ep.graph.sources for uid in calls)
        before=len(calls)
        empty=retriever.query(request.query,policy_controller=controller,allowed_chunk_ids=set(),max_chunk_setting=6)
        assert not empty["chunks"] and len(calls)==before
        records.append(dict(request_id=request.id,source_reads=len(calls),returned_sources=ids,
                            recommendations=payload["recommendations"],status=payload["status"],
                            original_method="Unmodified Retriever.query AST, NLP extraction stub only"))
    report=dict(standalone_process_exit=proc.returncode,standalone_recommendations=isolated["recommendation"],
                standalone_source_reads=isolated["reads"],standalone_grade_file_required=False,
                original_retriever_cases=len(records),original_source_queries=sum(r["source_reads"] for r in records),
                original_nonempty_cases=sum(bool(r["returned_sources"]) for r in records),cases=records,
                deployment="Local inference and original method hook verified; no online server deployment")
    dump(out/"integration_verification.json",report);print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=="__main__":main()
