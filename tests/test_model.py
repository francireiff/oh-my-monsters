"""Checkpoint schema and policy masking regression tests."""
import unittest
import numpy as np
import torch
from oh_my_monsters.game import A, Game
from oh_my_monsters.model import Net


class ModelTests(unittest.TestCase):
    def test_feature_and_action_schema(self):
        game = Game()
        observation = game.reset(42)
        self.assertEqual(observation.shape, (121,))
        self.assertEqual(len(A), 78)
        self.assertEqual(game.mask().shape, (78,))

    def test_mask(self):
        game = Game()
        observation = game.reset(42)
        mask = torch.tensor(game.mask()[None, :])
        model = Net(121)
        distribution, value = model(torch.tensor(observation[None, :]), mask)
        self.assertEqual(value.shape, (1,))
        self.assertTrue(torch.all(distribution.probs[~mask] == 0))
        self.assertAlmostEqual(float(distribution.probs.sum().detach()), 1, places=6)

    def test_seeded_setup(self):
        first, second = Game(), Game()
        np.testing.assert_array_equal(first.reset(17), second.reset(17))
        self.assertEqual(first.cs, second.cs)
        self.assertEqual(first.ps, second.ps)
