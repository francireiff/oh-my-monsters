"""Regression tests for the game rules."""

import unittest, random
from oh_my_monsters.game import Game, IDX, D, NEW

class Rules(unittest.TestCase):

    def game(self):
        g = Game()
        g.reset(42)
        g.phase = 'actions'
        g.v = [0] * 13
        g.p = [1, 1]
        g.e = [0, 5]
        g.a = [3, 3]
        g.tax = g.bonus = 0
        g.f = g.val = True
        g.talked = False
        g.demo = 0
        g.speed = 2
        return g

    def step(self, g, a):
        g.step(IDX[a])

    def test_graph(self):
        self.assertEqual(D[1, 12], 1)
        self.assertEqual(D[7, 12], 1)
        self.assertEqual(D[1, 7], 2)
        self.assertTrue((D[1:, 1:] < 99).all())

    def test_free_demo(self):
        g = self.game()
        g.v[1] = 2
        self.step(g, ('discount_demo', 0, 0))
        self.assertEqual((g.e[0], g.demo, g.a[0], g.f), (0, 1, 2, False))
        self.assertNotIn(('demo', 0, 0), g.legal())

    def test_tax(self):
        g = self.game()
        g.v[1] = 1
        g.tax = 1
        g.bonus = 1
        self.step(g, ('discount_demo', 0, 0))
        self.assertEqual(g.e[0], 0)
        self.assertEqual((g.tax, g.bonus), (0, 0))

    def test_talk(self):
        g = self.game()
        self.step(g, ('talk', 0, 0))
        self.assertEqual(g.e, [1, 6])
        self.assertNotIn(('talk', 1, 0), g.legal())

    def test_free_queue_after_actions(self):
        g = self.game()
        g.v[1] = 1
        g.a = [0, 0]
        self.step(g, ('free_queue', 1, 0))
        self.assertEqual((g.v[1], g.demo, g.val), (0, 0, False))

    def test_limit_end_round(self):
        g = self.game()
        g.v[1] = 8
        self.assertFalse(g.done)
        self.step(g, ('end', 0, 0))
        self.assertEqual(g.reason, 'crowd')

    def test_random_games(self):
        rng = random.Random(5)
        for s in range(250):
            g = Game()
            g.reset(s)
            steps = 0
            while not g.done:
                self.step(g, rng.choice(g.legal()))
                steps += 1
                self.assertTrue(all((0 <= e <= 6 for e in g.e)))
                self.assertTrue(all((v >= 0 for v in g.v)))
                self.assertEqual(g.v[12], 0)
                self.assertLessEqual(sum(g.v), 11)
                self.assertLess(steps, 110)
if __name__ == '__main__':
    unittest.main()
