import random
import unittest
from dataclasses import replace, fields
from unittest.mock import patch
import numpy as np
import torch
from fvgraph.dataset import synthetic
from fvgraph.agent_env import RawRequest
from fvgraph.agent_data import environment_for
from fvgraph.agent_eval import judge_raw, candidate_labels
from fvgraph.agent_model import Tokenizer, GraphQNet, RawAgent, observe, pack
from fvgraph.agent_train import collect, annotate, auxiliary_loss


class RawAgentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(7)
        self.ep=synthetic(81001,'train','conflict')
        self.config=dict(max_reads=6,max_steps=18,max_lookups=8)
        self.tokenizer=Tokenizer.fit([self.ep])
        self.model=GraphQNet(len(self.tokenizer.vocabulary))
        self.agent=RawAgent(self.model,self.tokenizer)

    def test_raw_interface_contains_no_structured_conditions_or_fact_objects(self):
        self.assertEqual({f.name for f in fields(RawRequest)}, {'query','candidates','seeds','query_keys','k'})
        env=environment_for(self.ep,self.config)
        self.assertFalse(hasattr(env,'ledger'));self.assertFalse(hasattr(env,'grades'))
        self.assertFalse(hasattr(env,'packets'));self.assertEqual(env.texts,{})

    def test_future_facts_and_grades_cannot_change_initial_observation(self):
        before=observe(environment_for(self.ep,self.config),self.tokenizer)
        self.ep.grades={}
        self.ep.packets={s:replace(p,text='different unseen text',facts=()) for s,p in self.ep.packets.items()}
        after=observe(environment_for(self.ep,self.config),self.tokenizer)
        for k in ('words','numbers','docs','doc_numbers','meta','adjacency','targets'):
            np.testing.assert_array_equal(before[k],after[k])

    def test_final_candidate_is_selected_by_agent_without_fixed_gate(self):
        env=environment_for(self.ep,self.config)
        bad=next(c for c,g in self.ep.grades.items() if g==0)
        env.step(next(a for a in env.actions() if a.startswith('READ:')))
        env.step('SUBMIT:'+bad);result=env.result()
        self.assertEqual(result['recommendation'],[bad])
        self.assertEqual(judge_raw(self.ep,result)['false_fraction'],1.)

    def test_text_graph_and_q_receive_gradients_from_rl_loss(self):
        env=environment_for(self.ep,self.config)
        env.step(next(a for a in env.actions() if a.startswith('READ:')))
        obs=observe(env,self.tokenizer);q,_,_=self.model(pack([obs]))
        idx=next(i for i,a in enumerate(obs['actions']) if a.startswith('SUBMIT:'))
        (q[0,idx]-2.).square().backward()
        for parameter in (self.model.text.embedding.weight,self.model.query_proj[0].weight,self.model.advantage[0].weight):
            self.assertIsNotNone(parameter.grad);self.assertGreater(float(parameter.grad.abs().sum()),0.)

    def test_padding_preserves_logits_and_no_nan_on_unread_documents(self):
        env=environment_for(self.ep,self.config);a=observe(env,self.tokenizer)
        bridge=synthetic(81002,'train','bridge');b=observe(environment_for(bridge,self.config),self.tokenizer)
        with torch.no_grad():
            single=self.model(pack([a]))[0][0,:len(a['actions'])]
            batch=self.model(pack([a,b]))[0][0,:len(a['actions'])]
        self.assertTrue(torch.isfinite(single).all())
        torch.testing.assert_close(single,batch,atol=1e-5,rtol=1e-5)

    def test_train_annotations_and_judging_only_after_collection(self):
        original_environment=self.ep.environment
        from fvgraph.agent_data import environment_for as original_factory
        active=[]
        def factory(ep,config,template):
            env=original_factory(ep,config,template);active.append(env);return env
        from fvgraph.agent_train import annotate as original_annotate, judge_raw as original_judge
        def delayed_annotate(*args):
            self.assertTrue(active[-1].done);return original_annotate(*args)
        def delayed_judge(*args):
            self.assertTrue(active[-1].done);return original_judge(*args)
        with patch('fvgraph.agent_train.environment_for',factory),patch('fvgraph.agent_train.annotate',delayed_annotate),patch('fvgraph.agent_train.judge_raw',delayed_judge):
            replay,result=collect(self.ep,self.agent,random.Random(7),.9,self.config)
        self.assertAlmostEqual(result['training_return'],result['final_utility']-result['initial_utility']-result['cost'])
        self.assertTrue(replay)

    def test_no_feedback_control_does_not_judge_or_annotate(self):
        with patch('fvgraph.agent_train.judge_raw',side_effect=AssertionError('judge used')),patch('fvgraph.agent_train.annotate',side_effect=AssertionError('labels used')):
            replay,result=collect(self.ep,self.agent,random.Random(8),.9,self.config,feedback=False)
        self.assertTrue(all(r['reward']<=0 and r['ret']<=0 for r in replay))

    def test_annotation_targets_are_excluded_from_neural_input(self):
        env=environment_for(self.ep,self.config);obs=observe(env,self.tokenizer)
        record=annotate(self.ep,env.texts,obs)
        packed=pack([record['obs']])
        self.assertNotIn('cert',packed);self.assertNotIn('source',packed)
        loss=auxiliary_loss(self.model,[record]);self.assertTrue(torch.isfinite(loss))

    def test_original_text_callback_is_once_per_actual_read(self):
        env=environment_for(self.ep,self.config);calls=[]
        env.loader=lambda s:(calls.append(s) or self.ep.packets[s].text)
        action=next(a for a in env.actions() if a.startswith('READ:'));env.step(action)
        self.assertEqual(len(calls),1)
        with self.assertRaises(ValueError):env.step(action)
        with self.assertRaises(ValueError):Tokenizer.fit([replace(self.ep,split='validation')])

    def test_deduplicated_text_matches_outputs_and_gradients(self):
        ids,numbers=self.tokenizer.encode(self.ep.packets[next(iter(self.ep.packets))].text)
        ids=torch.from_numpy(np.stack([ids,ids,ids]));numbers=torch.from_numpy(np.stack([numbers,numbers,numbers]))
        a=self.model.text(ids,numbers,deduplicate=False)
        b=self.model.text(ids,numbers,deduplicate=True)
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
        a.sum().backward();first=self.model.text.embedding.weight.grad.clone();self.model.zero_grad()
        b.sum().backward();torch.testing.assert_close(first,self.model.text.embedding.weight.grad,atol=1e-5,rtol=1e-5)

    def test_same_corpus_different_query_requires_different_answers(self):
        from fvgraph.agent_data import vary_goals
        variants=vary_goals([self.ep])
        self.assertTrue(all(v.graph is self.ep.graph for v in variants))
        self.assertTrue(all(v.packets is self.ep.packets for v in variants))
        self.assertNotEqual(variants[0].grades,variants[1].grades)
        self.assertFalse(any(variants[2].grades.values()))
        a=observe(environment_for(variants[0],self.config),self.tokenizer)
        b=observe(environment_for(variants[1],self.config),self.tokenizer)
        self.assertFalse(np.array_equal(a['numbers'][0],b['numbers'][0]))

    def test_terminal_reward_matrix_matches_independent_actual_submission(self):
        from fvgraph.agent_eval import terminal_values
        env=environment_for(self.ep,self.config)
        sid=next(a[5:] for a in env.actions() if a.startswith('READ:'));env.step('READ:'+sid)
        actions=env.actions();targets=terminal_values(self.ep,list(env.texts),actions)
        baseline=judge_raw(self.ep,env.prefix())['utility']
        for action,target in zip(actions,targets):
            if action.startswith('SUBMIT:'):
                row=dict(recommendation=action[7:].split(','),read_sources=list(env.texts),cost=0.)
                self.assertAlmostEqual(target,judge_raw(self.ep,row)['utility']-baseline)

    def test_integer_sequence_keys_match_full_row_deduplication(self):
        env=environment_for(self.ep,self.config);obs=observe(env,self.tokenizer)
        data=pack([obs,obs]);fallback={k:v for k,v in data.items() if k not in ('word_keys','doc_keys')}
        with torch.no_grad():
            a=self.model(data)[0];b=self.model(fallback)[0]
        torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)

    def test_ensemble_repeats_same_member_policy_and_uses_legal_actions(self):
        from fvgraph.agent_model import EnsembleRawAgent
        env=environment_for(self.ep,self.config);ensemble=EnsembleRawAgent([self.agent,self.agent])
        self.assertEqual(ensemble.choose(env),self.agent.choose(env))
        env.step(ensemble.choose(env))
        self.assertIn(ensemble.choose(env),env.actions())

    def test_zero_initialized_semantic_branch_preserves_parent_and_can_learn(self):
        env=environment_for(self.ep,self.config);env.step(next(a for a in env.actions() if a.startswith('READ:')))
        obs=observe(env,self.tokenizer);data=pack([obs])
        extended=GraphQNet(len(self.tokenizer.vocabulary),evidence_bottleneck=True)
        missing=extended.load_state_dict(self.model.state_dict(),strict=False)
        self.assertTrue(all(k.startswith('evidence_projection.') for k in missing.missing_keys))
        with torch.no_grad():torch.testing.assert_close(extended(data)[0],self.model(data)[0],atol=1e-5,rtol=1e-5)
        torch.nn.init.normal_(extended.evidence_projection.weight,std=.01)
        i=next(i for i,a in enumerate(obs['actions']) if a.startswith('SUBMIT:'))
        extended(data)[0][0,i].backward()
        self.assertGreater(float(extended.source_head.weight.grad.abs().sum()),0.)

    def test_feasible_candidate_without_two_read_sources_is_penalized(self):
        good=next(c for c,g in self.ep.grades.items() if g)
        env=environment_for(self.ep,self.config)
        ids=[s for s,v in self.ep.graph.sources.items() if good in v.candidates]
        env.visible.update(ids);env.step('READ:'+ids[0])
        row=dict(recommendation=[good],read_sources=list(env.texts),cost=env.total_cost)
        self.assertEqual(judge_raw(self.ep,row)['false_fraction'],1.)
        env.step('READ:'+ids[1]);row.update(read_sources=list(env.texts),cost=env.total_cost)
        self.assertEqual(judge_raw(self.ep,row)['false_fraction'],0.)

    def test_vectorized_evaluation_matches_independent_trajectories(self):
        from fvgraph.agent_model import run_batch
        episodes=[self.ep,synthetic(81003,'train','bridge')]
        a=[environment_for(ep,self.config) for ep in episodes]
        b=[environment_for(ep,self.config) for ep in episodes]
        for env in a:
            while not env.done:env.step(self.agent.choose(env))
        rows=run_batch(self.agent,b)
        for env,row in zip(a,rows):
            self.assertEqual(env.result()['recommendation'],row['recommendation'])
            self.assertEqual([t['action'] for t in env.trace],[t['action'] for t in row['trace']])


if __name__=='__main__':unittest.main()
