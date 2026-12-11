import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from fvgraph.dataset import synthetic
from fvgraph.ppo import ObservationSchema
from fvgraph.qlearning import ActionValue, DoubleQPolicy, collect_q, train_double_q
from fvgraph.learning import load_policy
from fvgraph.rollout_value import branched_targets


class DoubleQTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(7)
        self.ep = synthetic(320, "train", "units")
        self.schema = ObservationSchema.fit([self.ep])
        self.policy = DoubleQPolicy([ActionValue(self.schema.size), ActionValue(self.schema.size)], self.schema)
        self.config = dict(max_reads=6, max_steps=18, max_lookups=8)

    def test_stop_is_exact_zero_with_zero_parameter_gradient(self):
        env = self.ep.environment(min_reads=0)
        actions = env.actions(); x = torch.from_numpy(self.schema.encode(env, actions))
        model = self.policy.models[0]; model(x)[actions.index("STOP")].backward()
        self.assertTrue(all(torch.all(p.grad == 0) for p in model.parameters()))
        _, q = self.policy.values(env, actions)
        self.assertEqual(q[actions.index("STOP")], 0.)

    def test_multistep_targets_equal_executed_return_at_terminal(self):
        replay, result = collect_q(self.ep, self.policy, random.Random(7), .6, self.config, n_step=100)
        for _, reward, nxt, done, ret in replay:
            self.assertTrue(done); self.assertEqual(len(nxt), 0)
            self.assertAlmostEqual(reward, ret)
        self.assertAlmostEqual(result["shaped_return"], result["training_final_utility"] - result["training_initial_utility"] - result["cost"])

    def test_evaluator_never_enters_collection_and_no_feedback_has_no_judge(self):
        original_environment, original_judge, active = self.ep.environment, self.ep.judge, []
        def environment(**kwargs):
            env = original_environment(**kwargs); active.append(env); return env
        def judge(result):
            self.assertTrue(active[-1].done); return original_judge(result)
        self.ep.environment, self.ep.judge = environment, judge
        with patch('fvgraph.learning.heuristic', side_effect=AssertionError("Expert action used")):
            collect_q(self.ep, self.policy, random.Random(9), .5, self.config)
        self.ep.judge = lambda _: self.fail("No-feedback queried labels")
        replay, _ = collect_q(self.ep, self.policy, random.Random(9), .5, self.config, feedback=False)
        self.assertTrue(all(r[1] <= 0 and r[4] <= 0 for r in replay))

    def test_single_step_replay_has_legal_next_action_features(self):
        replay, _ = collect_q(self.ep, self.policy, random.Random(4), .3, self.config, n_step=1)
        for x, reward, nxt, done, ret in replay:
            self.assertEqual(x.shape, (self.schema.size,))
            self.assertEqual(done, len(nxt) == 0)
            self.assertTrue(np.isfinite(x).all())

    def test_train_split_guard_and_restored_checkpoint(self):
        val = [synthetic(321, "validation", "units")]
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                train_double_q(val, val, seed=7, epochs=1, folder=folder, config=self.config)
            policy, summary = train_double_q([self.ep], val, seed=7, epochs=1, folder=folder, config=self.config)
            restored, saved = load_policy(Path(folder) / "value.pt")
            env = val[0].environment()
            np.testing.assert_array_equal(policy.values(env)[1], restored.values(env)[1])
            self.assertEqual(summary["episodes_seen"], 1)
            self.assertEqual(saved["version"], "FV-Graph-DoubleQ-1")

    def test_branch_targets_execute_all_actions_without_expert_policy(self):
        with patch('fvgraph.learning.heuristic', side_effect=AssertionError("Expert action used")):
            row, counts = branched_targets(self.ep, self.policy, random.Random(3), self.config, .5)
        self.assertEqual(len(row["x"]), len(row["y"]))
        self.assertEqual(counts["suffixes"], len(row["y"]))
        self.assertGreater(counts["interactions"], len(row["y"]))
        stop = row["x"][:, 8] == 1
        np.testing.assert_allclose(row["y"][stop], 0., atol=1e-8)
        self.ep.judge = lambda _: self.fail("No-feedback branch consulted labels")
        row, _ = branched_targets(self.ep, self.policy, random.Random(3), self.config, .5, feedback=False)
        self.assertTrue(np.all(row["y"] <= 1e-8))


if __name__ == "__main__": unittest.main()
