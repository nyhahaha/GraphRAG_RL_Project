import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from fvgraph.dataset import synthetic
from fvgraph.environment import Environment, Graph
from fvgraph.evidence import Condition, Source, Packet, Fact
from fvgraph.planning import BudgetAwarePolicy


class PlanningTests(unittest.TestCase):
    def test_fit_rejects_validation_and_test(self):
        for split in ("validation", "test"):
            with self.assertRaises(ValueError):
                BudgetAwarePolicy.fit([synthetic(11, split, "units")])

    def test_priors_roundtrip_and_no_grades_needed(self):
        ep = synthetic(12, "train", "conflict")
        ep.grades = None
        policy = BudgetAwarePolicy.fit([ep])
        self.assertLess(policy.pass_rates["strength"], policy.pass_rates["material"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "planner.json"
            policy.save(path)
            self.assertEqual(policy.pass_rates, BudgetAwarePolicy.load(path).pass_rates)

    def test_inference_ignores_future_packets_and_grades(self):
        ep = synthetic(13, "test", "conflict")
        policy = BudgetAwarePolicy({"strength": .4, "temperature": .99, "material": .99})
        first = policy.choose(ep.environment())
        ep.grades = {}; ep.packets = {}  # choice must not load a packet
        self.assertEqual(first, policy.choose(ep.environment()))

    def test_does_not_stop_with_unresolved_better_candidate(self):
        ep = synthetic(14, "test", "units")
        # Make the lower-preference feasible candidate complete; a higher one
        # remains unknown, so having k outputs alone must not trigger STOP.
        good = sorted((c for c, grade in ep.grades.items() if grade), key=ep.request.candidates.get)
        req = replace(ep.request, k=1)
        env = Environment(ep.graph, req, ep.packets.__getitem__)
        for sid, src in ep.graph.sources.items():
            if good[0] in src.candidates:
                env.visible.add(sid); env.step("READ:" + sid)
        self.assertTrue(env.recommendation())
        self.assertNotEqual("STOP", BudgetAwarePolicy().choose(env))

    def test_hard_conflict_is_pruned_but_soft_conflict_is_not(self):
        ep = synthetic(15, "test", "conflict")
        bad = next(c for c, grade in ep.grades.items() if not grade)
        req = replace(ep.request, candidates={bad: 1.})
        sources = {s: v for s, v in ep.graph.sources.items() if bad in v.candidates}
        graph = Graph(sources, {}, {}, {"q": tuple(sources)}, {})
        req = replace(req, query_keys=("q",), seeds=())
        for hard in (True, False):
            conditions = tuple(replace(c, hard=hard) if c.key == "strength" else c for c in req.conditions)
            env = Environment(graph, replace(req, conditions=conditions), ep.packets.__getitem__)
            sid = next(s for s, v in sources.items() if "strength" in v.hints)
            env.step("READ:" + sid)
            action = BudgetAwarePolicy().choose(env)
            self.assertEqual(action == "STOP", hard)

    def test_missing_hints_do_not_prove_impossibility(self):
        ep = synthetic(16, "test", "units")
        graph = replace(ep.graph, sources={s: replace(v, hints=()) for s, v in ep.graph.sources.items()})
        env = Environment(graph, ep.request, ep.packets.__getitem__)
        action = BudgetAwarePolicy().choose(env)
        self.assertIn(action, env.actions())
        self.assertNotEqual(action, "STOP")

    def test_duplicate_catalog_groups_cannot_meet_requirement(self):
        ep = synthetic(17, "test", "duplicate")
        bad = next(c for c, grade in ep.grades.items() if not grade)
        env = Environment(ep.graph, replace(ep.request, candidates={bad: 1.}), ep.packets.__getitem__, min_reads=0)
        self.assertEqual(BudgetAwarePolicy().choose(env), "STOP")

    def test_budget_and_bridge_rollout(self):
        policy = BudgetAwarePolicy.fit([synthetic(18, "train", "conflict")])
        for family in ("bridge", "duplicate", "infeasible", "scope", "units"):
            ep = synthetic(19, "test", family)
            env = ep.environment(max_reads=3, max_steps=8, max_lookups=3)
            calls = []
            env.loader = lambda sid: (calls.append(sid) or ep.packets[sid])
            while not env.done:
                action = policy.choose(env)
                self.assertIn(action, env.actions())
                env.step(action)
            self.assertLessEqual(env.reads, 3)
            self.assertLessEqual(env.lookups, 3)
            self.assertEqual(len(calls), len(set(calls)))


if __name__ == "__main__":
    unittest.main()
