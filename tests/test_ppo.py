import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from fvgraph.dataset import synthetic
from fvgraph.learning import load_policy
from fvgraph.ppo import ObservationSchema, ActorCritic, PPOPolicy, collect_ppo, gae, pack, train_ppo


class PPOTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.train = [synthetic(120 + i, "train", f) for i, f in enumerate(("units", "conflict", "bridge"))]
        self.schema = ObservationSchema.fit(self.train)
        self.policy = PPOPolicy(ActorCritic(self.schema.size), self.schema)
        self.config = dict(max_reads=6, max_steps=18, max_lookups=8)

    def test_schema_has_no_future_packet_or_grade_dependency(self):
        ep = self.train[0]
        before = self.schema.encode(ep.environment())
        ep.packets = {}; ep.grades = {}
        after = self.schema.encode(ep.environment())
        np.testing.assert_array_equal(before, after)
        self.assertEqual(before.shape[1], self.schema.size)
        with self.assertRaises(ValueError):
            ObservationSchema.fit([synthetic(1, "test", "units")])

    def test_feedback_only_after_termination_and_reward_telescopes(self):
        ep = self.train[0]
        original_env, original_judge, active = ep.environment, ep.judge, []
        def environment(**kwargs):
            env = original_env(**kwargs); active.append(env); return env
        def judge(result):
            self.assertTrue(active[-1].done)
            return original_judge(result)
        ep.environment, ep.judge = environment, judge
        steps, result = collect_ppo(ep, self.policy, random.Random(7), self.config)
        expected = result["training_final_utility"] - result["training_initial_utility"] - result["cost"]
        self.assertAlmostEqual(sum(s["reward"] for s in steps), expected)
        # Reconstructed behavior probabilities must match those PPO records.
        for s in steps:
            with torch.no_grad():
                logp = self.policy.model.actor(torch.from_numpy(s["x"])).squeeze(-1).log_softmax(0)
            self.assertAlmostEqual(s["logp"], float(logp[s["index"]]), places=5)

    def test_no_feedback_calls_no_judge_and_has_cost_only_reward(self):
        ep = self.train[0]
        ep.judge = lambda _: self.fail("No-feedback control consulted labels")
        steps, result = collect_ppo(ep, self.policy, random.Random(8), self.config, feedback=False)
        self.assertTrue(all(s["reward"] <= 0 for s in steps))
        self.assertAlmostEqual(sum(s["reward"] for s in steps), -result["cost"])

    def test_masking_and_batch_padding_do_not_change_action_distribution(self):
        env = self.train[0].environment()
        x = self.schema.encode(env)
        small = x[:2]
        xx, mask = pack([dict(x=x), dict(x=small)])
        with torch.no_grad():
            logits, value = self.policy.model(xx, mask)
            single, single_value = self.policy.model(torch.from_numpy(small)[None], torch.ones(1, 2, dtype=torch.bool))
        np.testing.assert_allclose(logits[1, :2], single[0], atol=1e-6)
        self.assertAlmostEqual(float(value[1]), float(single_value[0]), places=6)
        self.assertTrue(torch.all(logits[1, 2:] < -1e8))

    def test_gae_lambda_one_equals_monte_carlo_minus_baseline(self):
        adv, ret = gae([-.1, .2, 1.], [.5, .7, .9], lam=1.)
        np.testing.assert_allclose(ret, [1.1, 1.2, 1.], atol=1e-6)
        np.testing.assert_allclose(adv, [.6, .5, .1], atol=1e-6)

    def test_critic_loss_does_not_update_actor(self):
        x = self.schema.encode(self.train[0].environment())
        _, value = self.policy.model(torch.from_numpy(x)[None], torch.ones(1, len(x), dtype=torch.bool))
        value.sum().backward()
        self.assertTrue(all(p.grad is None for p in self.policy.model.actor.parameters()))
        self.assertTrue(any(p.grad is not None for p in self.policy.model.critic.parameters()))

    def test_inference_never_calls_rules_and_stop_is_network_selected(self):
        env = self.train[0].environment(min_reads=0)
        with patch('fvgraph.learning.heuristic', side_effect=AssertionError("Rule called")):
            action = self.policy.choose(env)
        self.assertIn(action, env.actions())
        # Setting an actor that scores STOP's public type bit directly proves
        # that stopping uses the same learned logits as all other actions.
        self.policy.model.actor = torch.nn.Linear(self.schema.size, 1, bias=False)
        with torch.no_grad():
            self.policy.model.actor.weight.zero_(); self.policy.model.actor.weight[0, 8] = 10.
        self.assertEqual(self.policy.choose(env), "STOP")

    def test_real_training_updates_weights_and_checkpoint_roundtrips(self):
        val = [synthetic(150, "validation", "units")]
        with tempfile.TemporaryDirectory() as folder:
            policy, summary = train_ppo(self.train, val, seed=7, epochs=1, folder=folder, config=self.config)
            restored, saved = load_policy(Path(folder) / "value.pt")
            self.assertGreater(summary["updates"], 0)
            self.assertEqual(summary["episodes_seen"], len(self.train))
            self.assertEqual(policy.choose(val[0].environment()), restored.choose(val[0].environment()))
            self.assertEqual(saved["version"], "FV-Graph-PPO-1")


if __name__ == "__main__": unittest.main()
