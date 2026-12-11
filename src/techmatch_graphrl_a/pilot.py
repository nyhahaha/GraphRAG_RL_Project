"""Honest feasibility benchmark on original caches, with weak lexical labels.

These generated requests concern explicit abstract mentions, not enterprise
technical compatibility. Corpus TF-IDF is a deliberately strong comparator:
if it solves the task, we reject the task as evidence of graph necessity.
"""
import argparse
import hashlib
import itertools
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .search import Finding, ReadResult, GraphView, run

FACETS = {
    "experimental": r"\b(?:experiment\w*|measur\w*|test(?:s|ed|ing)?)\b",
    "simulation": r"\b(?:simulat\w*|finite[- ]element|molecular dynamics)\b",
    "optimization": r"\boptimi[sz]\w*\b",
    "comparison": r"\b(?:compar\w*|baseline\w*)\b",
    "uncertainty": r"\b(?:uncertain\w*|stochastic\w*|probabilistic\w*)\b",
    "realtime": r"\b(?:real[- ]time|online|streaming)\b",
    "efficiency": r"\b(?:efficien\w*|latency|throughput|speedup)\b",
    "security": r"\b(?:secur\w*|attack\w*|malicious|privacy)\b",
    "reinforcement": r"\breinforcement learning\b",
    "robustness": r"\brobust\w*\b",
    "temperature": r"\b(?:temperature\w*|thermal\w*|cooling)\b",
    "accuracy": r"\b(?:accura\w*|precision|recall)\b",
}
EXPANSION = {
    "experimental": "experiment experiments experimental measured measurement testing tested",
    "simulation": "simulation simulations simulated finite element molecular dynamics",
    "optimization": "optimization optimized optimal optimise",
    "comparison": "comparison compared baseline",
    "uncertainty": "uncertainty uncertain stochastic probabilistic",
    "realtime": "real time online streaming",
    "efficiency": "efficient efficiency latency throughput speedup",
    "security": "security attack malicious privacy",
    "reinforcement": "reinforcement learning",
    "robustness": "robust robustness",
    "temperature": "temperature thermal cooling",
    "accuracy": "accuracy precision recall",
}
NOISE = set("title abstract author authors paper study research method result analysis approach model system application development technology technique framework process problem data based use effect work review algorithm keyword keywords venue year introduction conclusion reference scholar bio new novel task performance different proposed using high low learning information international journal et al".split())
FEATURES = ["bias", "topic_title", "topic_index", "facet_title_mean",
            "facet_title_min", "facet_index_mean", "facet_index_min",
            "topic_tfidf", "constraint_tfidf", "title_constraint_tfidf",
            "source_degree", "facet_pair_title"]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def tokens(text):
    return re.findall(r"[a-z][a-z0-9]+", text.lower())


def topic_pattern(topic):
    return r"\b"+re.escape(topic)+r"\b"


def patterns(task):
    return [("topic", topic_pattern(task["topic"]))]+[(f, FACETS[f]) for f in task["facets"]]


class Corpus:
    def __init__(self, folder, excluded_titles):
        self.name = folder.name
        tree = json.loads((folder/"tree.json").read_text(encoding="utf-8"))
        self.records = {}
        self.deduplicated = 0
        for uid, node in tree.items():
            raw = node.get("text", "")
            if node.get("children") is not None or not raw.startswith("Title:") or "Abstract:" not in raw:
                continue
            title = raw.splitlines()[0][6:].strip()
            key = " ".join(tokens(title))
            body = raw.split("Abstract:", 1)[1].strip()
            if len(body) < 80:
                continue
            if key in excluded_titles:
                self.deduplicated += 1
                continue
            excluded_titles.add(key)
            self.records[uid] = dict(title=title, body=body, key=key)
        self.ids = sorted(self.records)
        self.titles = {s: self.records[s]["title"] for s in self.ids}
        raw_index = json.loads((folder/"index_Spacy.json").read_text(encoding="utf-8"))
        self.postings = {t: tuple(sorted(set(ids)&set(self.ids))) for t, ids in raw_index.items()
                         if re.fullmatch(r"[a-z][a-z]+", t) and t not in NOISE}
        self.postings = {t: ids for t, ids in self.postings.items() if ids}
        self.inverse = {s: set() for s in self.ids}
        for term, ids in self.postings.items():
            for uid in ids:
                self.inverse[uid].add(term)
        edges = json.loads((folder/"graph_Spacy.json").read_text(encoding="utf-8"))
        neighbors = defaultdict(set)
        for a, b, *_ in edges:
            if a in self.postings and b in self.postings:
                neighbors[a].add(b); neighbors[b].add(a)
        self.neighbors = {t: tuple(sorted(neighbors[t])) for t in self.postings}
        # Full-text TF-IDF is an index, built without request labels. Policies
        # receive its similarities, never the raw text or regex truth vector.
        self.counts = {s: Counter(tokens(self.records[s]["title"]+" "+self.records[s]["body"])) for s in self.ids}
        self.title_counts = {s: Counter(tokens(self.titles[s])) for s in self.ids}
        df = Counter(t for c in self.counts.values() for t in c)
        self.idf = {t: math.log((len(self.ids)+1)/(f+1))+1 for t, f in df.items()}
        self.vec = {s: self.vector(self.counts[s]) for s in self.ids}
        self.title_vec = {s: self.vector(self.title_counts[s]) for s in self.ids}
        self._feature_cache = {}

    def vector(self, counts):
        v = {t: (1+math.log(n))*self.idf[t] for t, n in counts.items() if t in self.idf}
        norm = math.sqrt(sum(x*x for x in v.values())) or 1
        return {t: x/norm for t, x in v.items()}

    def sim(self, query, title=False):
        q = self.vector(Counter(tokens(query)))
        return {s: sum(q.get(t, 0)*v for t, v in vec.items())
                for s, vec in (self.title_vec if title else self.vec).items()}

    def features(self, task):
        if task["id"] in self._feature_cache:
            return self._feature_cache[task["id"]]
        q = task["topic"]
        cq = q+" "+" ".join(EXPANSION[f] for f in task["facets"])
        topic, constrained, title_sim = self.sim(q), self.sim(cq), self.sim(cq, True)
        rows = []
        for s in self.ids:
            title_flags = [float(bool(re.search(FACETS[f], self.titles[s], re.I))) for f in task["facets"]]
            indexed = " ".join(self.inverse[s])
            index_flags = [float(bool(re.search(FACETS[f], indexed, re.I))) for f in task["facets"]]
            rows.append([1., float(bool(re.search(topic_pattern(q), self.titles[s], re.I))),
                         float(q in self.inverse[s]), np.mean(title_flags), min(title_flags),
                         np.mean(index_flags), min(index_flags), topic[s], constrained[s], title_sim[s],
                         min(1., len(self.inverse[s])/80), float(all(title_flags))])
        result = np.asarray(rows, dtype=np.float32), topic, constrained
        self._feature_cache[task["id"]] = result
        return result

    def read(self, uid, task):
        # One actual source payload per callback. Evidence is restricted to the
        # abstract; titles are navigation metadata, not proof of an experiment.
        body = self.records[uid]["body"]
        findings = []
        for cid, pat in patterns(task):
            match = re.search(pat, body, re.I)
            findings.append(Finding(cid, "support", match.start(), match.end()) if match
                            else Finding(cid, "unknown"))
        return ReadResult(uid, body, tuple(findings))

    def weak_truth(self, task):
        # Full-corpus labels belong to training/evaluation, never Search state.
        return np.array([all(re.search(pat, self.records[s]["body"], re.I)
                             for _, pat in patterns(task)) for s in self.ids], dtype=np.float32)

    def make_view(self, task, probabilities, constrained_order=False):
        _, topic, constrained = self.features(task)
        order_score = constrained if constrained_order else topic
        order = tuple(sorted(self.ids, key=lambda s: (-order_score[s], s)))
        seeds = (task["topic"],) if task["topic"] in self.postings else ()
        return GraphView(self.titles, self.postings, self.neighbors, order, seeds,
                         dict(zip(self.ids, map(float, probabilities))))


def tasks_for(corpus, split, count=40):
    # Topics are selected from title/index metadata, WITHOUT checking whether
    # any source satisfies the requested pair. Impossible requests are retained.
    eligible = [t for t, ids in corpus.postings.items() if 3 <= len(ids) <= .35*len(corpus.ids)
                and any(t in tokens(title) for title in corpus.titles.values()) and len(t) >= 4]
    rng = random.Random(int(corpus.name[:8], 16)+20261207)
    eligible = sorted(eligible); rng.shuffle(eligible)
    pairs = list(itertools.combinations(sorted(FACETS), 2)); rng.shuffle(pairs)
    out = []
    for i in range(min(count, len(eligible)*2)):
        topic = eligible[i % len(eligible)]
        facets = list(pairs[i % len(pairs)])
        out.append(dict(id=f"{corpus.name}:{i:03d}", corpus=corpus.name, split=split,
                        topic=topic, facets=facets,
                        request=f"Find a paper whose abstract explicitly mentions {topic} and both {facets[0]} and {facets[1]}. Absence means unknown, not technical conflict."))
    return out


def fit_prior(corpora, tasks, output):
    train = [t for t in tasks if t["split"] == "train"]
    xs = np.concatenate([corpora[t["corpus"]].features(t)[0] for t in train])
    ys = np.concatenate([corpora[t["corpus"]].weak_truth(t) for t in train])
    torch.manual_seed(20261207)
    x, y = torch.from_numpy(xs), torch.from_numpy(ys)
    weight = torch.nn.Parameter(torch.zeros(len(FEATURES)))
    optimizer = torch.optim.Adam([weight], lr=.03)
    for _ in range(600):
        pred = x@weight
        loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, y)+.0001*(weight[1:]**2).sum()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    w = weight.detach().numpy()
    # Temperature selected on validation sources only, unweighted Brier score.
    val = [t for t in tasks if t["split"] == "validation"]
    candidates = []
    for temp in [.5, 1., 2.]:
        errors = []
        for t in val:
            c = corpora[t["corpus"]]; p = predict(c.features(t)[0], w, temp)
            errors.extend(((p-c.weak_truth(t))**2).tolist())
        candidates.append((float(np.mean(errors)), temp))
    score, temp = min(candidates)
    dump(output/"prior.json", dict(features=FEATURES, weights=w.tolist(), temperature=temp,
                                  validation_brier=score, train_rows=len(ys),
                                  train_positive_rate=float(ys.mean()), optimizer_updates=600,
                                  purpose="Supervised joint evidence prior; no reinforcement learning"))
    return w, temp


def predict(features, weights, temperature):
    logits = np.clip(features@weights/temperature, -20, 20)
    return 1/(1+np.exp(-logits))


def evaluate(corpora, tasks, w, temp, *, cost, budgets=(2, 4, 8)):
    rows = []
    for task in tasks:
        c = corpora[task["corpus"]]
        p = predict(c.features(task)[0], w, temp)
        truth = c.weak_truth(task)
        for budget in budgets:
            for method in ["topic_dense", "constraint_tfidf", "graph_coverage", "direct_prior", "decision_value", "decision_value_conservative"]:
                view = c.make_view(task, p, constrained_order=method == "constraint_tfidf")
                loads = []
                def loader(uid):
                    loads.append(uid)
                    return c.read(uid, task)
                policy_method = "topic_dense" if method == "constraint_tfidf" else method
                conservative = method == "decision_value_conservative"
                if conservative:
                    policy_method = "decision_value"
                search = run(view, [k for k, _ in patterns(task)], loader, policy_method,
                             budget=budget, cost=cost, independent=not conservative)
                uid = search.recommend()
                success = bool(uid is not None and truth[c.ids.index(uid)] == 1)
                assert loads == [s for tr in search.trace for s in tr["source_ids"]]
                assert len(loads) == len(set(loads)) == search.reads <= budget
                rows.append(dict(task_id=task["id"], corpus=c.name, split=task["split"],
                                 method=method, budget=budget, feasible=bool(truth.any()),
                                 success=success, false_recommendation=uid is not None and not success,
                                 recommendation=uid, reads=search.reads, chars=search.chars,
                                 calls=sum(bool(tr["source_ids"]) for tr in search.trace),
                                 trace=search.trace))
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["budget"], row["method"])].append(row)
    out = []
    for (split, budget, method), group in sorted(groups.items()):
        feasible = [r for r in group if r["feasible"]]
        out.append(dict(split=split, budget=budget, method=method, tasks=len(group),
                        feasible_tasks=len(feasible),
                        supported_discovery=float(np.mean([r["success"] for r in feasible])) if feasible else None,
                        success_all=float(np.mean([r["success"] for r in group])),
                        false_recommendations=sum(r["false_recommendation"] for r in group),
                        mean_reads=float(np.mean([r["reads"] for r in group])),
                        mean_calls=float(np.mean([r["calls"] for r in group])),
                        mean_chars=float(np.mean([r["chars"] for r in group]))))
    return out


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(); torch.set_num_threads(1); start = time.perf_counter()
    base = args.root/"iterations/iteration03a"; out = base/"reports"; out.mkdir(parents=True, exist_ok=True)
    cache = args.root/"data/real_graphs"
    protocol = dict(version="A0.1", date="2026-12-07", tasks_per_corpus=40,
                    split="First 3 scholar caches train, fourth validation, last 2 test; title dedup across caches",
                    task="Automatically generated abstract explicit-mention requests; lexical weak supervision",
                    budgets=[2,4,8], cost_candidates=[0., .01, .03, .06],
                    validation_selection="Max supported discovery minus .03 mean_reads/8 on validation budget 4; ties lower cost",
                    test_policy="Freeze supervised prior and cost before evaluating test requests; caches have been used in earlier work",
                    graph_gate="A must beat constraint TF-IDF and direct prior on supported discovery at budget 4 before claiming graph necessity",
                    deployment="Local only; no remote service, no LLM fine-tuning; not expert technical-feasibility evaluation")
    dump(base/"protocol.json", protocol)
    # Fingerprint old implementation and results before any pilot work.
    old = list((args.root/"src/techmatch_graphrl_v2").glob("*.py"))+list((args.root/"iterations/iteration02/reports").glob("*.json"))
    inputs = list(cache.glob("*/*.json"))
    hashes = {str(p.relative_to(args.root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in old+inputs}
    dump(out/"input_hashes.json", hashes)
    corpora, tasks, excluded = {}, [], set()
    for i, folder in enumerate(sorted(cache.iterdir())):
        split = "train" if i < 3 else "validation" if i == 3 else "test"
        c = Corpus(folder, excluded); corpora[c.name] = c
        tasks.extend(tasks_for(c, split))
    dump(base/"data/tasks.json", tasks)
    dump(out/"corpus_manifest.json", {name: dict(sources=len(c.ids), original_entities=len(c.postings),
                                               original_directed_adjacencies=sum(map(len,c.neighbors.values())),
                                               duplicate_titles_removed=c.deduplicated)
                                           for name,c in corpora.items()})
    w, temp = fit_prior(corpora, tasks, out)
    val_tasks = [t for t in tasks if t["split"] == "validation"]
    selection = []
    for cost in protocol["cost_candidates"]:
        val_rows = evaluate(corpora, val_tasks, w, temp, cost=cost, budgets=(4,))
        metric = next(x for x in aggregate(val_rows) if x["method"] == "decision_value")
        selection.append(dict(cost=cost, score=metric["supported_discovery"]-.03*metric["mean_reads"]/8, metric=metric))
    chosen = max(selection, key=lambda r: (r["score"], -r["cost"]))["cost"]
    dump(out/"selection.json", dict(cost=chosen, prior_temperature=temp, candidates=selection,
                                   frozen_before_test=True))
    selected_hash = hashlib.sha256((out/"selection.json").read_bytes()+(out/"prior.json").read_bytes()).hexdigest()
    rows = evaluate(corpora, [t for t in tasks if t["split"] != "train"], w, temp, cost=chosen)
    (out/"trajectories.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf-8")
    summary = aggregate(rows)
    dump(out/"summary.json", summary)
    test4 = {r["method"]: r for r in summary if r["split"] == "test" and r["budget"] == 4}
    proposed = test4["decision_value"]["supported_discovery"]
    gate = proposed > max(test4[m]["supported_discovery"] for m in ["constraint_tfidf", "direct_prior"])
    changes = [str(p) for p in old+inputs if hashes[str(p.relative_to(args.root))] != hashlib.sha256(p.read_bytes()).hexdigest()]
    status = dict(scope=protocol["task"], graph_necessity_gate_passed=gate,
                  gate_is_exploratory_not_statistical_proof=True,
                  recommended_next_step="Independent semantic/constraint evidence tasks needed before RL scaling",
                  reinforcement_learning_run=False,
                  selected_model_sha256=selected_hash, original_file_changes=changes,
                  total_trajectories=len(rows), elapsed_seconds=time.perf_counter()-start)
    dump(out/"stage_status.json", status)
    print(json.dumps(dict(status=status, test_budget4=test4),ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
