"""Differentiable raw-text encoder, graph attention and pointer-action Q head."""
import math
import re
from collections import Counter
import numpy as np
import torch
from torch import nn
from .agent_env import KINDS


class Tokenizer:
    length = 48
    def __init__(self, vocabulary): self.vocabulary = dict(vocabulary);self.cache={};self.sequence_ids={};self.key_cache={}

    @staticmethod
    def tokens(text):
        text = re.sub(r'\b[cs][0-9a-f]{9}\d+\b', 'identifier', text.lower())
        return re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|[a-z_]+|[^\s]', text)

    @classmethod
    def fit(cls, episodes):
        from .agent_data import raw_request
        if any(e.split != 'train' for e in episodes): raise ValueError('Vocabulary must use train only')
        counts = Counter()
        for ep in episodes:
            texts = [raw_request(ep, i).query for i in (0,1,2,3,6)]
            texts += [p.text for p in ep.packets.values()]
            texts += [s.title + ' ' + ' '.join(s.hints) for s in ep.graph.sources.values()]
            texts += list(ep.graph.retrieval) + ['candidate entity group bridge topic']
            for text in texts:
                counts.update(t for t in cls.tokens(text) if not re.fullmatch(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', t))
        return cls({'<pad>': 0, '<unk>': 1, '<number>': 2, **{t: i + 3 for i, t in enumerate(sorted(counts))}})

    def encode(self, text):
        if text in self.cache:return self.cache[text]
        ids = np.zeros(self.length, np.int64); numbers = np.zeros(self.length, np.float32)
        for i, t in enumerate(self.tokens(text)[:self.length]):
            try:
                numbers[i] = np.clip(float(t) / 1000., -10, 10); ids[i] = 2
            except ValueError: ids[i] = self.vocabulary.get(t, 1)
        if len(self.cache)<16000:self.cache[text]=(ids,numbers)
        return ids, numbers

    def sequence_key(self,text):
        if text in self.key_cache:return self.key_cache[text]
        ids,numbers=self.encode(text);value=ids.tobytes()+numbers.tobytes()
        if value not in self.sequence_ids:self.sequence_ids[value]=len(self.sequence_ids)+1
        result=self.sequence_ids[value]
        if len(self.key_cache)<16000:self.key_cache[text]=result
        return result


def observe(env, tokenizer):
    """Only public graph, raw query and text of already executed READs."""
    graph = env.graph; req = env.request
    candidates = sorted(req.candidates, key=lambda c: (-req.candidates[c], c))
    sources = sorted(graph.sources)
    entities = sorted(set(graph.postings) | set(graph.neighbors) |
                      {v for vs in graph.neighbors.values() for v in vs} | env.entities)
    groups = sorted({s.group for s in graph.sources.values()})
    queries = list(req.query_keys)
    names = [('query', '')] + [('candidate', c) for c in candidates] + [('source', s) for s in sources]
    names += [('entity', e) for e in entities] + [('group', g) for g in groups] + [('search', q) for q in queries]
    index = {name: i for i, name in enumerate(names)}
    n = len(names); adjacency = np.eye(n, dtype=bool)
    words = np.zeros((n, tokenizer.length), np.int64); numbers = np.zeros_like(words, dtype=np.float32)
    docs = np.zeros_like(words); doc_numbers = np.zeros_like(numbers)
    word_keys=np.zeros(n,np.int64);doc_keys=np.full(n,tokenizer.sequence_key(''),np.int64)
    types = np.zeros(n, np.int64); meta = np.zeros((n, 8), np.float32)
    type_ids = {'query': 0, 'candidate': 1, 'source': 2, 'entity': 3, 'group': 4, 'search': 5}
    def edge(a, b):
        if a in index and b in index:
            i, j = index[a], index[b]; adjacency[i, j] = adjacency[j, i] = True
    for i, (kind, key) in enumerate(names):
        types[i] = type_ids[kind]; text = ''
        if kind == 'query':
            text = req.query
            meta[i] = [env.reads / env.max_reads, env.lookups / max(1, env.max_lookups), env.steps / env.max_steps,
                       len(env.selected) / req.k, len(env.visible) / max(1, len(sources)), 0, 0, 0]
        elif kind == 'candidate':
            meta[i, :3] = [req.candidates[key], key in env.selected,
                           (env.selected.index(key) + 1) / req.k if key in env.selected else 0]
            text = 'candidate'; edge(('query', ''), (kind, key))
        elif kind == 'source':
            source = graph.sources[key]
            text = source.title + ' ' + ' '.join(source.hints)
            meta[i, 3:5] = [key in env.visible, key in env.texts]; meta[i, 7] = source.relevance
            if key in env.texts:
                docs[i], doc_numbers[i] = tokenizer.encode(env.texts[key]);doc_keys[i]=tokenizer.sequence_key(env.texts[key])
            for c in source.candidates: edge((kind, key), ('candidate', c))
            edge((kind, key), ('group', source.group))
        elif kind == 'entity':
            text = key.split(':')[0] + ' entity'
            meta[i, 5:7] = [key in env.entities, key in env.expanded]
            for s in graph.postings.get(key, ()): edge((kind, key), ('source', s))
            for e in graph.neighbors.get(key, ()): edge((kind, key), ('entity', e))
        elif kind == 'group':
            text = 'group'; meta[i, 4] = min(1., sum(s in env.texts for s in sources if graph.sources[s].group == key) / 2)
            for s in sources:
                if graph.sources[s].group == key:
                    for c in graph.sources[s].candidates: edge((kind, key), ('candidate', c))
        elif kind == 'search':
            text = key
            for s in env.preview('SEARCH:' + key): edge((kind, key), ('source', s))
        words[i], numbers[i] = tokenizer.encode(text)
        word_keys[i]=tokenizer.sequence_key(text)
    actions = env.actions(); action_kind, targets, targets2 = [], [], []
    for action in actions:
        kind, _, key = action.partition(':'); action_kind.append(KINDS.index(kind))
        category = {'READ': 'source', 'EXPAND': 'entity', 'SEARCH': 'search', 'SUBMIT': 'candidate'}.get(kind, 'query')
        parts=key.split(',')
        targets.append(index[category, parts[0]])
        targets2.append(index['candidate',parts[1]] if kind=='SUBMIT' and len(parts)>1 else 0)
    return dict(words=words, numbers=numbers, docs=docs, doc_numbers=doc_numbers, types=types,
                word_keys=word_keys,doc_keys=doc_keys,key_namespace=id(tokenizer),
                meta=meta, adjacency=adjacency, action_kind=np.asarray(action_kind, np.int64),
                targets=np.asarray(targets, np.int64), targets2=np.asarray(targets2,np.int64), actions=actions,
                candidate_nodes={c: index['candidate', c] for c in candidates},
                source_nodes={s: index['source', s] for s in sources})


def pack(observations):
    b = len(observations); n = max(len(o['types']) for o in observations)
    a = max(len(o['actions']) for o in observations); length = observations[0]['words'].shape[1]
    result = {k: np.zeros((b, n, length), dtype=dtype) for k, dtype in
              [('words', np.int64), ('numbers', np.float32), ('docs', np.int64), ('doc_numbers', np.float32)]}
    result.update(types=np.zeros((b,n), np.int64), meta=np.zeros((b,n,8), np.float32),
                  adjacency=np.zeros((b,n,n), bool), node_mask=np.zeros((b,n), bool),
                  action_kind=np.zeros((b,a), np.int64), targets=np.zeros((b,a), np.int64),targets2=np.zeros((b,a),np.int64), action_mask=np.zeros((b,a), bool))
    fast=all(o.get('key_namespace')==observations[0].get('key_namespace') and 'word_keys' in o for o in observations)
    if fast:result.update(word_keys=np.zeros((b,n),np.int64),doc_keys=np.zeros((b,n),np.int64))
    for i, o in enumerate(observations):
        nnodes, nactions = len(o['types']), len(o['actions'])
        for k in ('words','numbers','docs','doc_numbers','types','meta'): result[k][i,:nnodes] = o[k]
        if fast:
            result['word_keys'][i,:nnodes]=o['word_keys'];result['doc_keys'][i,:nnodes]=o['doc_keys']
        result['adjacency'][i,:nnodes,:nnodes] = o['adjacency']
        result['node_mask'][i,:nnodes] = True
        result['adjacency'][i,nnodes:,nnodes:] = np.eye(n-nnodes, dtype=bool)
        result['action_kind'][i,:nactions] = o['action_kind']; result['targets'][i,:nactions] = o['targets']
        result['targets2'][i,:nactions]=o['targets2']
        result['action_mask'][i,:nactions] = True
    return {k: torch.from_numpy(v) for k,v in result.items()}


class TextEncoder(nn.Module):
    def __init__(self, vocab, hidden):
        super().__init__()
        self.embedding = nn.Embedding(vocab, 32, padding_idx=0)
        self.numeric = nn.Linear(1,32,bias=False)
        self.conv = nn.Conv1d(32,hidden,3,padding=1)
        self.output = nn.Linear(hidden*2,hidden)

    def forward(self, ids, numbers, deduplicate=True,keys=None):
        shape = ids.shape[:-1]; ids = ids.reshape(-1,ids.shape[-1]); numbers = numbers.reshape_as(ids)
        inverse=None
        if deduplicate and keys is not None:
            unique,inverse=torch.unique(keys.reshape(-1),return_inverse=True)
            representatives=torch.zeros(len(unique),dtype=torch.long)
            representatives.scatter_(0,inverse,torch.arange(len(inverse)))
            ids=ids[representatives];numbers=numbers[representatives]
        elif deduplicate:
            # Deterministic shared CNN: identical token/number sequences have
            # identical embeddings. Encode once, gather with gradients intact.
            unique,inverse=torch.unique(torch.cat([ids.float(),numbers],-1),dim=0,return_inverse=True)
            length=ids.shape[-1];ids=unique[:,:length].long();numbers=unique[:,length:]
        mask = ids != 0
        x = self.embedding(ids) + self.numeric(numbers.unsqueeze(-1))
        x = torch.relu(self.conv(x.transpose(1,2))).transpose(1,2)
        mean = (x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        maximum = x.masked_fill(~mask.unsqueeze(-1),-1e4).max(1).values
        maximum = maximum * mask.any(1,keepdim=True)
        value = self.output(torch.cat([mean,maximum],-1)) * mask.any(1,keepdim=True)
        if inverse is not None:value=value[inverse]
        return value.reshape(*shape,-1)


class GraphQNet(nn.Module):
    def __init__(self, vocab, hidden=64, attention=True,evidence_bottleneck=False):
        super().__init__()
        self.hidden, self.attention = hidden, attention
        self.text = TextEncoder(vocab, hidden)
        self.node_type = nn.Embedding(6,hidden)
        self.meta = nn.Linear(8,hidden)
        self.fusion = nn.Linear(hidden*3,hidden)
        self.query_proj = nn.ModuleList([nn.Linear(hidden,hidden,bias=False) for _ in range(2)])
        self.key_proj = nn.ModuleList([nn.Linear(hidden,hidden,bias=False) for _ in range(2)])
        self.value_proj = nn.ModuleList([nn.Linear(hidden,hidden) for _ in range(2)])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.source_head = nn.Linear(hidden*2,12)  # train-only 3 conditions x 4 evidence states
        self.certificate_head = nn.Linear(hidden,3)
        self.kind = nn.Embedding(5,16)
        self.value = nn.Sequential(nn.Linear(hidden*3,128),nn.ReLU(),nn.Linear(128,1))
        self.advantage = nn.Sequential(nn.Linear(hidden*5+22,128),nn.ReLU(),nn.Linear(128,1))
        nn.init.normal_(self.advantage[-1].weight,std=.01); nn.init.zeros_(self.advantage[-1].bias)
        nn.init.constant_(self.value[-1].bias,.2)
        self.evidence_bottleneck=evidence_bottleneck
        if evidence_bottleneck:
            self.evidence_projection=nn.Linear(12,hidden)
            nn.init.zeros_(self.evidence_projection.weight);nn.init.zeros_(self.evidence_projection.bias)

    def forward(self, data):
        text = self.text(data['words'],data['numbers'],keys=data.get('word_keys')); docs = self.text(data['docs'],data['doc_numbers'],keys=data.get('doc_keys'))
        query = text[:,0]; repeated_query = query[:,None].expand_as(text)
        source_logits = self.source_head(torch.cat([docs,repeated_query],-1)).reshape(*docs.shape[:2],3,4)
        h = torch.relu(self.fusion(torch.cat([text,docs,repeated_query],-1)))
        h = h + self.meta(data['meta']) + self.node_type(data['types'])
        if self.evidence_bottleneck:
            belief=source_logits.softmax(-1).flatten(-2)
            read_source=((data['types']==2)&(data['meta'][...,4]>0)).unsqueeze(-1)
            h=h+self.evidence_projection(belief)*read_source
        adjacency = data['adjacency'] & data['node_mask'][:,None,:]
        # Padded query nodes need a finite self row, then are zeroed by node_mask.
        adjacency = adjacency | (~data['node_mask'])[:,:,None] & torch.eye(h.shape[1],dtype=torch.bool)[None]
        for q,k,v,norm in zip(self.query_proj,self.key_proj,self.value_proj,self.norm):
            if self.attention:
                weights = (q(h) @ k(h).transpose(1,2))/math.sqrt(self.hidden)
                weights = weights.masked_fill(~adjacency,-1e9).softmax(-1)
            else:
                weights = adjacency.float()/adjacency.sum(-1,keepdim=True).clamp_min(1)
            h = norm(h+torch.relu(weights @ v(h)))
        h = h*data['node_mask'].unsqueeze(-1)
        mean = h.sum(1)/data['node_mask'].sum(1,keepdim=True).clamp_min(1)
        maximum = h.masked_fill(~data['node_mask'].unsqueeze(-1),-1e9).max(1).values
        context = torch.cat([h[:,0],mean,maximum],-1)
        target = h.gather(1,data['targets'].unsqueeze(-1).expand(-1,-1,self.hidden))
        target2=h.gather(1,data['targets2'].unsqueeze(-1).expand(-1,-1,self.hidden))
        certificate_logits = self.certificate_head(h)
        belief = certificate_logits.softmax(-1).gather(1,data['targets'].unsqueeze(-1).expand(-1,-1,3))
        belief2=certificate_logits.softmax(-1).gather(1,data['targets2'].unsqueeze(-1).expand(-1,-1,3))
        action_x = torch.cat([context[:,None].expand(-1,target.shape[1],-1),target,target2,self.kind(data['action_kind']),belief,belief2],-1)
        advantage = self.advantage(action_x).squeeze(-1)
        mean_a = (advantage*data['action_mask']).sum(1,keepdim=True)/data['action_mask'].sum(1,keepdim=True)
        q = self.value(context)+advantage-mean_a
        q = q * (data['action_kind'] != 0)  # ANSWER's stop-relative value is zero
        q = q.masked_fill(~data['action_mask'],-1e9)
        return q, certificate_logits, source_logits


class RawAgent:
    def __init__(self, model, tokenizer, margin=0.):
        self.model, self.tokenizer, self.margin = model, tokenizer, margin

    def choose(self, env):
        obs = observe(env,self.tokenizer)
        with torch.no_grad(): q = self.model(pack([obs]))[0][0,:len(obs['actions'])].numpy()
        index = int(q.argmax())
        if 'ANSWER' in obs['actions'] and q[index] <= self.margin: return 'ANSWER'
        return obs['actions'][index]

    def run(self, graph, request, loader, config):
        from .agent_env import RawEnvironment
        env = RawEnvironment(graph,request,loader,**config)
        while not env.done: env.step(self.choose(env))
        return env.result()


class EnsembleRawAgent(RawAgent):
    def __init__(self,agents,margin=0.):
        if not agents or any(a.tokenizer.vocabulary!=agents[0].tokenizer.vocabulary for a in agents):
            raise ValueError('Ensemble vocabularies must match')
        self.agents=list(agents);self.tokenizer=agents[0].tokenizer;self.margin=margin

    def choose(self,env):
        obs=observe(env,self.tokenizer);data=pack([obs])
        with torch.no_grad():q=torch.stack([a.model(data)[0][0] for a in self.agents]).mean(0)[:len(obs['actions'])].numpy()
        index=int(q.argmax())
        if 'ANSWER' in obs['actions'] and q[index]<=self.margin:return 'ANSWER'
        return obs['actions'][index]


def run_batch(agent,environments,batch_size=16):
    """Equivalent independent trajectories, with batched neural inference.
    Attention never crosses the batch dimension; unread documents stay masked.
    """
    models=[a.model for a in agent.agents] if isinstance(agent,EnsembleRawAgent) else [agent.model]
    while True:
        active=[env for env in environments if not env.done]
        if not active:break
        for start in range(0,len(active),batch_size):
            current=active[start:start+batch_size]
            observations=[observe(env,agent.tokenizer) for env in current]
            data=pack(observations)
            with torch.no_grad():q=torch.stack([model(data)[0] for model in models]).mean(0).numpy()
            for i,(env,obs) in enumerate(zip(current,observations)):
                values=q[i,:len(obs['actions'])];j=int(values.argmax())
                action='ANSWER' if 'ANSWER' in obs['actions'] and values[j]<=agent.margin else obs['actions'][j]
                env.step(action)
    return [env.result() for env in environments]
