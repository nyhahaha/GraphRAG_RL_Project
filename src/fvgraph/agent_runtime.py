"""Deployment-only checkpoint loading: no dataset, annotations or evaluator imports."""
from pathlib import Path
import torch
from .agent_model import Tokenizer, GraphQNet, RawAgent, EnsembleRawAgent

def load_agent(path,initial=False,pretrained=False):
    with Path(path).open('rb') as f:saved=torch.load(f,map_location='cpu',weights_only=True)
    if saved['version']=='RawGraphEnsemble-1':
        if initial or pretrained:raise ValueError('Load member checkpoints for initialization/pretraining controls')
        agents=[]
        for member in saved['members']:
            tokenizer=Tokenizer(member['vocabulary']);model=GraphQNet(len(tokenizer.vocabulary),member['hidden'],member['attention'],member.get('evidence_bottleneck',False))
            model.load_state_dict(member['state_dict']);model.eval();agents.append(RawAgent(model,tokenizer))
        return EnsembleRawAgent(agents,saved['margin']),saved
    if saved['version']!='RawGraphAgent-2':raise ValueError('Unsupported agent')
    tokenizer=Tokenizer(saved['vocabulary']);model=GraphQNet(len(tokenizer.vocabulary),saved['hidden'],saved['attention'],saved.get('evidence_bottleneck',False))
    model.load_state_dict(saved['initial_state'] if initial else saved['pretrained_state'] if pretrained else saved['state_dict']);model.eval()
    return RawAgent(model,tokenizer,0. if initial or pretrained else saved['margin']),saved


def save_ensemble(paths,path,margin,config):
    members=[]
    for p in paths:
        with Path(p).open('rb') as f:saved=torch.load(f,map_location='cpu',weights_only=True)
        members.append({**{k:saved[k] for k in ('state_dict','vocabulary','hidden','attention','seed')},'evidence_bottleneck':saved.get('evidence_bottleneck',False)})
    with Path(path).open('wb') as f:torch.save(dict(version='RawGraphEnsemble-1',members=members,margin=margin,environment=config),f)
