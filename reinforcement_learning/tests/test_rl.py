import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from gymnasium.utils.env_checker import check_env

from reinforcement_learning.envs import GAMMA, Courier, Level, transition
from reinforcement_learning.games import bandit, game
from reinforcement_learning.neural import QNet, loss_fn, target_values, train
from reinforcement_learning.run import run
from reinforcement_learning.tabular import control, generate, solve, world_model


class RLTests(unittest.TestCase):
    def test_contracts(self):
        for env, length in [(Courier(), 5), (Level(), 20)]:
            check_env(env, skip_render_check=True)
            env.reset(seed=2)
            for i in range(length):
                obs, _r, end, cut, _ = env.step(env.action_space.sample())
                self.assertTrue(env.observation_space.contains(obs))
                self.assertFalse(cut)
                self.assertEqual(end, i == length - 1)

    def test_brute_force_optimum(self):
        for start in [0, 1]:
            values = []
            for route in product((0, 1), repeat=5):
                s, total = start, 0
                for i, a in enumerate(route):
                    s, r = transition(s, a)
                    total += GAMMA**i * r
                values.append(total)
            self.assertAlmostEqual(max(values), solve()[start].max())

    def test_learned_model(self):
        np.testing.assert_allclose(world_model(generate(42, 4)), solve())
        with self.assertRaises(ValueError):
            world_model(generate(42, 1))
        np.testing.assert_array_equal(generate(2), generate(2))
        self.assertFalse(np.array_equal(generate(2), generate(3)))

    def test_tabular(self):
        for method in ["sarsa", "monte_carlo", "q_learning", "dyna_q"]:
            q, curve = control(method, 42, 250)
            self.assertTrue(np.isfinite(curve).all())
            np.testing.assert_array_equal(q[-1], [0, 0])
            if method == "dyna_q":
                np.testing.assert_allclose(q, solve(), atol=0.01)

    def test_double_selection(self):
        online = torch.tensor([[4.0, 1.0]])
        target = torch.tensor([[1.0, 9.0]])
        self.assertEqual(target_values(online, target, True).item(), 1.0)
        self.assertEqual(target_values(online, target, False).item(), 9.0)

    def test_terminal_and_penalty(self):
        net = QNet()
        for p in net.parameters():
            p.data.zero_()
        target = QNet()
        target.actions.bias.data.fill_(99.0)
        batch = torch.tensor([[0.0, 8.0, 1.0, 1.0, 10.0, 1.0]])
        self.assertAlmostEqual(float(loss_fn("dqn", net, target, batch).detach()), 0.5)
        self.assertAlmostEqual(
            float(loss_fn("cql", net, target, batch).detach()), 0.5 + 0.2 * np.log(2)
        )

    @patch("reinforcement_learning.neural.Courier", side_effect=AssertionError)
    def test_offline(self, _mock):
        data = generate(17)
        for method in ["bc", "cql"]:
            model = train(method, 1, 40, data)
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_games(self):
        a = game(True, 1)
        b = game(False, 1)
        np.testing.assert_array_equal(a[:, 2], a[:, 3])
        np.testing.assert_array_equal(b[:, 2], -b[:, 3])
        for name in ["ucb", "thompson", "contextual_ucb"]:
            self.assertTrue((np.diff(bandit(name, 2)) >= 0).all())

    def test_suite(self):
        with tempfile.TemporaryDirectory() as d:
            result = run(d, [5], 60, 20)
            self.assertEqual(len(result), 26)
            self.assertTrue(all(np.isfinite(r[3]) for r in result))
            self.assertGreater((Path(d) / "overview.png").stat().st_size, 1000)
            net = QNet(True)
            net.load_state_dict(
                torch.load(Path(d) / "5/dueling_dqn.pt", weights_only=True)
            )
            with self.assertRaises(ValueError):
                run(d, [1, 1])
