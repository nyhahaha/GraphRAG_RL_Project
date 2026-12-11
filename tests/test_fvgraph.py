import copy
import unittest
from dataclasses import replace
import numpy as np

from fvgraph.evidence import Condition,Fact,Packet,Source,Ledger
from fvgraph.environment import Environment,FEATURES
from fvgraph.dataset import synthetic
from fvgraph.controller import restrict_graph
from fvgraph.learning import rollout
from fvgraph.learning import ValueNet
from fvgraph.advantage import collect,AdvantagePolicy
import random
import torch


def numeric_packet(sid,cid,value,unit="C",context="default"):
    text=f"process temperature: {value} {unit}"
    return Packet(sid,text,(Fact(cid,"t",value,unit,0,len(text),context),))


class BoundEvidenceTests(unittest.TestCase):
    def test_kelvin_and_celsius_compare_in_same_dimension(self):
        ledger=Ledger(["a"],[Condition("t","number",180,"le","C")],min_groups=1)
        ledger.add(Source("s","",("a",),"g"),numeric_packet("s","a",433.15,"K"))
        self.assertTrue(ledger.complete("a"))

    def test_wrong_dimension_and_unquoted_number_fail(self):
        for packet in [numeric_packet("s","a",160,"MPa"),
                       Packet("s","temperature 999 C",(Fact("a","t",160,"C",0,17),))]:
            ledger=Ledger(["a"],[Condition("t","number",180,"le","C")],min_groups=1)
            with self.assertRaises(ValueError):ledger.add(Source("s","",("a",),"g"),packet)
            self.assertEqual(ledger.loaded,set())

    def test_conflict_survives_later_support(self):
        ledger=Ledger(["a"],[Condition("t","number",180,"le","C")],min_groups=1)
        ledger.add(Source("s1","",("a",),"g1"),numeric_packet("s1","a",250))
        ledger.add(Source("s2","",("a",),"g2"),numeric_packet("s2","a",160))
        self.assertEqual(ledger.evidence("a","t")[0],"inconsistent")
        self.assertFalse(ledger.complete("a"))

    def test_new_conflict_withdraws_previously_supported_candidate(self):
        ledger=Ledger(["a"],[Condition("t","number",180,"le","C")],min_groups=1)
        ledger.add(Source("s1","",("a",),"g1"),numeric_packet("s1","a",160))
        self.assertTrue(ledger.complete("a"))
        ledger.add(Source("s2","",("a",),"g2"),numeric_packet("s2","a",250))
        self.assertFalse(ledger.complete("a"))

    def test_wrong_scope_is_unknown(self):
        ledger=Ledger(["a"],[Condition("t","number",180,"le","C")],min_groups=1)
        ledger.add(Source("s","",("a",),"g"),numeric_packet("s","a",160,context="lab_other_material"))
        self.assertEqual(ledger.evidence("a","t")[0],"unknown")

    def test_candidate_cannot_borrow_another_candidate_evidence(self):
        ledger=Ledger(["a","b"],[Condition("t","number",180,"le","C")],min_groups=1)
        ledger.add(Source("s","",("a",),"g"),numeric_packet("s","a",160))
        self.assertTrue(ledger.complete("a"));self.assertFalse(ledger.complete("b"))
        with self.assertRaises(ValueError):ledger.add(Source("wrong","",("b",),"g"),numeric_packet("wrong","a",160))

    def test_duplicate_groups_cannot_complete_two_source_requirement(self):
        ledger=Ledger(["a"],[Condition("t","number",180,"le","C")],min_groups=2)
        for sid in ["s1","s2"]:ledger.add(Source(sid,"",("a",),"same"),numeric_packet(sid,"a",160))
        self.assertFalse(ledger.complete("a"))
        ledger.add(Source("s3","",("a",),"different"),numeric_packet("s3","a",160))
        self.assertTrue(ledger.complete("a"))


class FeedbackEnvironmentTests(unittest.TestCase):
    def test_private_terminal_grades_never_change_initial_features(self):
        ep=synthetic(811,"test","bridge");env=ep.environment()
        old=env.features().copy();actions=env.actions()
        ep.grades={c:3-v for c,v in ep.grades.items()}
        ep.packets={s:replace(p,text=p.text+" secret changed") for s,p in ep.packets.items()}
        env2=ep.environment()
        self.assertEqual(actions,env2.actions());np.testing.assert_array_equal(old,env2.features())
        self.assertFalse(hasattr(env,"grades"));self.assertFalse(hasattr(env,"judge"))

    def test_cross_source_certificate_requires_actual_two_reads(self):
        ep=synthetic(812,"test","conflict");env=ep.environment()
        candidate=next(c for c,g in ep.grades.items() if g)
        ids=[s for s,v in ep.graph.sources.items() if candidate in v.candidates]
        env.visible.update(ids)
        env.step("READ:"+ids[0]);self.assertNotIn(candidate,env.recommendation())
        env.step("READ:"+ids[1]);self.assertIn(candidate,env.recommendation())
        with self.assertRaises(ValueError):env.step("READ:"+ids[0])

    def test_bridge_action_can_have_delayed_value_without_a_read(self):
        ep=synthetic(813,"test","bridge");env=ep.environment()
        root=ep.request.seeds[0];env.step("EXPAND:"+root)
        bridge=ep.graph.neighbors[root][0]
        self.assertIn("EXPAND:"+bridge,env.actions())
        reads=env.reads;env.step("EXPAND:"+bridge)
        self.assertEqual(env.reads,reads)
        self.assertTrue(set(ep.graph.neighbors[bridge])<=env.entities)

    def test_all_retrieval_tools_obey_allowlist(self):
        ep=synthetic(814,"test","bridge");allowed={next(iter(ep.graph.sources))}
        graph=restrict_graph(ep.graph,allowed);calls=[]
        env=Environment(graph,ep.request,lambda s:(calls.append(s) or ep.packets[s]))
        for _ in range(20):
            actions=env.actions()
            if env.done:break
            action=next((a for a in actions if a.startswith("READ:")),
                        next((a for a in actions if a!="STOP"),"STOP"))
            env.step(action)
        self.assertTrue(set(calls)<=allowed);self.assertEqual(len(calls),len(set(calls)))

    def test_terminal_judge_only_called_after_stop(self):
        ep=synthetic(815,"test","units");original=ep.judge;calls=[]
        def judge(result):
            self.assertTrue(result["trace"][-1]["action"]=="STOP" or result["steps"]==14)
            calls.append(result["request_id"]);return original(result)
        ep.judge=judge
        result,transitions=rollout(ep,method="constraint_rule")
        self.assertEqual(len(calls),1)
        self.assertAlmostEqual(transitions[0][-1],result["metrics"]["reward"])
        self.assertTrue(all(len(t[0])==len(FEATURES) for t in transitions))

    def test_budget_exhaustion_terminates_with_actual_read_counts(self):
        ep=synthetic(816,"test","duplicate")
        result,_=rollout(ep,method="coverage",config=dict(max_reads=2,max_steps=5,max_lookups=2))
        self.assertLessEqual(result["reads"],2);self.assertLessEqual(result["steps"],5)
        self.assertLessEqual(result["lookups"],2)


class StopRelativeFeedbackTests(unittest.TestCase):
    def test_prefix_feedback_is_only_scored_after_actual_termination(self):
        ep=synthetic(1901,"train","bridge");original_env=ep.environment;original_judge=ep.judge;active=[]
        def environment(**kwargs):
            env=original_env(**kwargs);active.append(env);return env
        def judge(result):
            self.assertTrue(active[-1].done)
            return original_judge(result)
        ep.environment=environment;ep.judge=judge
        history,result=collect(ep,ValueNet(),random.Random(7),.8,dict(max_reads=6,max_steps=18,max_lookups=8))
        for step in history:
            self.assertAlmostEqual(step["target"],result["feedback_final_utility"]-step["remaining_cost"]-step["stop_feedback"])
            if step["actions"][step["index"]]=="STOP":self.assertAlmostEqual(step["target"],0.)

    def test_no_feedback_contains_no_hidden_positive_quality_target(self):
        ep=synthetic(1902,"train","units")
        history,result=collect(ep,ValueNet(),random.Random(9),.8,dict(max_reads=6,max_steps=18,max_lookups=8),feedback=False)
        self.assertEqual(result["feedback_final_utility"],0.)
        self.assertTrue(all(s["target"]<=0 and s["stop_feedback"]==0 for s in history))

    def test_inference_stop_value_is_zero_not_second_learned_prediction(self):
        ep=synthetic(1903,"test","scope");env=ep.environment();env.step(next(a for a in env.actions() if a.startswith("READ:")))
        policy=AdvantagePolicy([ValueNet()]);actions,q=policy.values(env)
        self.assertEqual(float(q[actions.index("STOP")]),0.)


if __name__=="__main__":unittest.main()
