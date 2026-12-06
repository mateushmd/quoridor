import unittest

from quoridor import ai
from quoridor.env import QuoridorEnv, blocker_action, greedy_action
from quoridor.game import Quoridor
from quoridor.vec2 import Vec2


def play(game, record):
    for t in record.split():
        x, y = "abcdefghi".index(t[0]), int(t[1]) - 1
        if len(t) == 3:
            assert game.place_wall(Vec2(x + 1, y + 1), t[2] == "h")
        else:
            assert game.move(game.legal_moves_view().index(Vec2(x, y)))


class TestBlocker(unittest.TestCase):
    def test_runs_like_greedy_when_opponent_is_far(self):
        game = Quoridor()
        self.assertEqual(blocker_action(game), greedy_action(game))

    def test_blocks_opponent_near_goal(self):
        game = Quoridor()
        play(game, "e2 e8 e3 e7 e4 e6 e5 e4 e6 d8h e7 e3 e8 b8h d8 a6v c8 a8v b8 b7v b7 e2")
        before = ai.distance(game, 1)
        action = blocker_action(game)
        self.assertEqual(action[0], "wall")
        self.assertTrue(ai.apply_action(game, action))
        self.assertGreater(ai.distance(game, 1), before)

    def test_env_accepts_blocker(self):
        env = QuoridorEnv(opponents="blocker", seed=0)
        _, info = env.reset()
        self.assertEqual(info["opponent"], "blocker")


if __name__ == "__main__":
    unittest.main()
