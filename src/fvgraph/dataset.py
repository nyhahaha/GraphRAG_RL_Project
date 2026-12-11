"""Public index / private source separation and terminal evaluation contract."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import math
import random
import re
from .evidence import Condition, Source, Fact, Packet
from .environment import Graph, Request, Environment


@dataclass
class Episode:
    graph: Graph
    request: Request
    packets: dict
    grades: dict
    family: str
    split: str

    def environment(self, **kwargs):
        return Environment(self.graph,self.request,lambda s:self.packets[s],**kwargs)

    def judge(self, result):
        # This method is called only AFTER a trajectory terminates. It is not
        # passed to Environment, feature extraction, or inference controller.
        ranked=result["recommendation"];grades=self.grades
        ideal=sorted(grades.values(),reverse=True)[:self.request.k]
        dcg=sum((2**grades.get(c,0)-1)/math.log2(i+2) for i,c in enumerate(ranked))
        idcg=sum((2**v-1)/math.log2(i+2) for i,v in enumerate(ideal))
        feasible={c for c,v in grades.items() if v>0}
        hits=len(set(ranked)&feasible);bad=len(set(ranked)-feasible)
        ndcg=dcg/idcg if idcg else float(not ranked)
        recall=hits/min(len(feasible),self.request.k) if feasible else float(not ranked)
        false_fraction=bad/max(1,len(ranked))
        utility=2*ndcg+.5*recall-3*false_fraction
        return dict(utility=utility,ndcg=ndcg,recall=recall,false_fraction=false_fraction,
                    hits=hits,feasible=len(feasible),outputs=len(ranked),
                    correct_abstention=bool(not feasible and not ranked),
                    reward=utility-result["cost"])


def serialize(episode):
    g,r=episode.graph,episode.request
    public=dict(request=asdict(r),sources={s:asdict(v) for s,v in g.sources.items()},
                postings=dict(g.postings),neighbors=dict(g.neighbors),retrieval=dict(g.retrieval),
                source_entities=dict(g.source_entities),split=episode.split,family=episode.family)
    private=dict(request_id=r.id,packets={s:asdict(v) for s,v in episode.packets.items()},grades=episode.grades)
    return public,private


def save_dataset(folder,episodes):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    pubs,privs=zip(*(serialize(e) for e in episodes))
    for name,rows in [("public.jsonl",pubs),("private.jsonl",privs)]:
        (folder/name).write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf-8")


def load_dataset(folder):
    folder=Path(folder)
    public=[json.loads(l) for l in (folder/"public.jsonl").read_text(encoding="utf-8").splitlines()]
    private={r["request_id"]:r for r in (json.loads(l) for l in (folder/"private.jsonl").read_text(encoding="utf-8").splitlines())}
    out=[]
    for p in public:
        rr=p["request"];rr["conditions"]=tuple(Condition(**c) for c in rr["conditions"])
        for k in ("seeds","query_keys"):rr[k]=tuple(rr[k])
        request=Request(**rr)
        sources={s:Source(**{**v,"candidates":tuple(v["candidates"]),"hints":tuple(v["hints"])}) for s,v in p["sources"].items()}
        graph=Graph(sources,p["postings"],p["neighbors"],p["retrieval"],p["source_entities"])
        raw=private[request.id]
        packets={s:Packet(v["source_id"],v["text"],tuple(Fact(**f) for f in v["facts"])) for s,v in raw["packets"].items()}
        out.append(Episode(graph,request,packets,raw["grades"],p["family"],p["split"]))
    return out


def synthetic(seed, split, family):
    """Controlled multi-source numerical tasks; NOT real industrial evidence."""
    rng=random.Random(seed);salt=hashlib.sha256(str(seed).encode()).hexdigest()[:9]
    ids=["c"+salt+str(i) for i in range(4)];rng.shuffle(ids)
    preferences={c:v for c,v in zip(ids,[1.,.9,.8,.7])}
    conditions=(Condition("material",target="alloy_A"),
                Condition("temperature","number",180,"le","C"),
                Condition("strength","number",500,"ge","MPa"))
    good=set(rng.sample(ids,2)) if family!="infeasible" else set()
    sources={};packets={};postings={};neighbors={};source_entities={};headers=[];details=[]
    for j,c in enumerate(ids):
        entity="candidate:"+c;bridge="bridge:"+c;postings[bridge]=();neighbors[bridge]=(entity,)
        local=[]
        # All candidates have plausible first evidence. The second independent
        # source contains the decisive strength value; its value is NOT public.
        for part in (0,1):
            sid="s"+salt+str(j)+str(part);group=sid
            strength=650 if c in good else 350
            context="other_process" if family=="scope" and c not in good else "default"
            values=[("material","alloy_A",""),("temperature",160,"C")] if part==0 else [("strength",strength,"MPa")]
            if family=="units" and part==0:values[1]=("temperature",433.15,"K")
            lines=[];facts=[];cursor=0
            for key,value,unit in values:
                line=f"{key}: {value} {unit}; context: {context}.\n"
                facts.append(Fact(c,key,value,unit,cursor,cursor+len(line),context));lines.append(line);cursor+=len(line)
            text="".join(lines)
            hints=tuple(key for key,_,_ in values)
            sources[sid]=Source(sid,f"{c} {'overview' if part==0 else 'measured strength'}",(c,),group,hints,.95-j*.05 if part==0 else .4-j*.03)
            packets[sid]=Packet(sid,text,tuple(facts));source_entities[sid]=(bridge,) if family=="bridge" else (entity,)
            local.append(sid);(headers if part==0 else details).append(sid)
        postings[entity]=tuple(local);neighbors[entity]=()
        if family=="duplicate":
            sid=local[1];src=sources[sid]
            sources[sid]=Source(src.id,src.title,src.candidates,sources[local[0]].group if c not in good else src.group,src.hints,src.relevance)
            if c not in good:
                # Positive-looking duplicate provenance cannot establish a
                # two-source certificate even when all local numbers pass.
                p=packets[sid];text=p.text.replace("350","650")
                f=p.facts[0];packets[sid]=Packet(sid,text,(Fact(c,f.key,650,f.unit,f.start,f.end,f.context),))
    root="topic:"+salt;postings[root]=tuple(headers);neighbors[root]=tuple("bridge:"+c if family=="bridge" else "candidate:"+c for c in ids)
    # Full-text-like direct searches remain available to every method. The
    # graph is not allowed a larger corpus than direct retrieval.
    all_order=tuple(headers+details)
    retrieval={"topic":all_order,"strength":tuple(details+headers),"temperature":all_order,"material":all_order}
    request=Request("syn-"+salt,"alloy_A temperature<=180C strength>=500MPa",preferences,conditions,(root,),tuple(retrieval),k=2,min_groups=2)
    graph=Graph(sources,postings,neighbors,retrieval,source_entities)
    grades={c:(3 if preferences[c]>=.9 else 2) if c in good else 0 for c in ids}
    return Episode(graph,request,packets,grades,family,split)


def build_synthetic():
    episodes=[];families=["bridge","conflict","duplicate","scope","units","infeasible"]
    for split,count,offset in [("train",144,120000),("validation",48,220000),("test",96,320000)]:
        episodes.extend(synthetic(offset+i,split,families[i%len(families)]) for i in range(count))
    return episodes


def original_cache_episodes(root, per_cache=12):
    """Real author bindings and original graph, lexical weak evidence only."""
    from techmatch_graphrl_a.pilot import Corpus, FACETS, EXPANSION, tokens
    episodes=[];excluded=set()
    for cache_index,folder in enumerate(sorted((Path(root)/"data/real_graphs").iterdir())):
        c=Corpus(folder,excluded)
        tree=json.loads((folder/"tree.json").read_text(encoding="utf-8"))
        authors={}
        for sid in c.ids:
            match=re.search(r"^Authors:\s*(.+)$",tree[sid]["text"],re.M)
            authors[sid]=tuple(a.strip() for a in match.group(1).split(",") if a.strip()) if match else ()
        counts={a:sum(a in aa for aa in authors.values()) for aa in authors.values() for a in aa}
        # Remove near-universal cache owner; otherwise every task recommends
        # the same scholar regardless of which papers were discovered.
        candidates={a:n/len(c.ids) for a,n in counts.items() if 2<=n<=.60*len(c.ids)}
        candidates=dict(sorted(candidates.items(),key=lambda x:(-x[1],x[0]))[:30])
        if not candidates:continue
        topics=sorted(t for t,ss in c.postings.items() if 3<=len(ss)<=.35*len(c.ids) and len(t)>=4 and any(t in tokens(title) for title in c.titles.values()))
        rng=random.Random(420000+cache_index);rng.shuffle(topics)
        facets=sorted(FACETS)
        for i in range(min(per_cache,len(topics))):
            topic=topics[i];pair=rng.sample(facets,2)
            conditions=tuple(Condition(f,"pattern",FACETS[f]) for f in pair)
            source_meta={};packets={};inferred={a:set() for a in candidates};groups={a:set() for a in candidates}
            score=c.sim(topic+" "+" ".join(EXPANSION[f] for f in pair))
            for sid in c.ids:
                linked=tuple(a for a in authors[sid] if a in candidates)
                source_meta[sid]=Source(sid,c.titles[sid],linked,c.records[sid]["key"],
                    tuple(f for f in pair if re.search(FACETS[f]," ".join(sorted(c.inverse[sid])),re.I)),score[sid])
                body=c.records[sid]["body"];facts=[]
                if re.search(r"\b"+re.escape(topic)+r"\b",body,re.I):
                    for f in pair:
                        m=re.search(FACETS[f],body,re.I)
                        if m:
                            for author in linked:
                                facts.append(Fact(author,f,m.group(),"",m.start(),m.end()))
                                inferred[author].add(f);groups[author].add(c.records[sid]["key"])
                packets[sid]=Packet(sid,body,tuple(facts))
            postings=dict(c.postings);neighbors=dict(c.neighbors)
            for author in candidates:
                postings["author:"+author]=tuple(s for s in c.ids if author in authors[s])
                neighbors["author:"+author]=()
            source_entities={s:tuple([t for t in c.inverse[s] if t==topic]+["author:"+a for a in authors[s] if a in candidates]) for s in c.ids}
            topic_score=c.sim(topic)
            retrieval={"topic":tuple(sorted(c.ids,key=lambda s:(-topic_score[s],s)))}
            for f in pair:
                fs=c.sim(topic+" "+EXPANSION[f]);retrieval[f]=tuple(sorted(c.ids,key=lambda s:(-fs[s],s)))
            split="train" if cache_index<3 else "validation" if cache_index==3 else "test"
            request=Request(f"real-{folder.name}-{i:03d}",f"scholar with {topic}: {pair}",candidates,conditions,(topic,),tuple(retrieval),k=2,min_groups=2)
            grades={a:3 if set(pair)<=inferred[a] and len(groups[a])>=2 else 0 for a in candidates}
            episodes.append(Episode(Graph(source_meta,postings,neighbors,retrieval,source_entities),request,packets,grades,"real_author_weak",split))
    return episodes
