"""Train raw-text agent; no test evaluation in this entry point."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from fvgraph.dataset import load_dataset
from fvgraph.agent_train import train
from fvgraph.agent_data import vary_goals

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=7);p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--pretrain-epochs',type=int,default=16)
    p.add_argument('--n-step',type=int,default=1);p.add_argument('--warmstart',type=Path)
    p.add_argument('--mc-weight',type=float,default=0.)
    p.add_argument('--evidence-bottleneck',action='store_true');p.add_argument('--resume-selected',action='store_true')
    p.add_argument('--learning-rate',type=float,default=.0005)
    p.add_argument('--pooling',action='store_true');p.add_argument('--no-feedback',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(1)
    data=load_dataset(ROOT/'data/public_synthetic')
    config=json.loads((ROOT/'configs/public.json').read_text(encoding='utf-8'))
    train(vary_goals([e for e in data if e.split=='train']),vary_goals([e for e in data if e.split=='validation'],holdout=True),
          seed=args.seed,epochs=args.epochs,folder=args.output,config=config,
          attention=not args.pooling,pretrain_epochs=args.pretrain_epochs,feedback=not args.no_feedback,n_step=args.n_step,warmstart=args.warmstart,mc_weight=args.mc_weight,evidence_bottleneck=args.evidence_bottleneck,resume_selected=args.resume_selected,learning_rate=args.learning_rate)

if __name__=='__main__':main()
