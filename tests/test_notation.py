import unittest

from quoridor.notation import action_notation, game_record, square
from quoridor.vec2 import Vec2


class TestNotation(unittest.TestCase):
    def test_squares(self):
        self.assertEqual(square(4, 0), "e1")
        self.assertEqual(square(4, 8), "e9")
        self.assertEqual(square(0, 0), "a1")
        self.assertEqual(square(8, 8), "i9")

    def test_actions(self):
        self.assertEqual(action_notation(("move", 0, Vec2(4, 1))), "e2")
        self.assertEqual(action_notation(("wall", Vec2(1, 1), True)), "a1h")
        self.assertEqual(action_notation(("wall", Vec2(8, 8), False)), "h8v")
        self.assertEqual(action_notation(("wall", Vec2(5, 3), True)), "e3h")

    def test_game_record(self):
        self.assertEqual(game_record(["e2", "e8", "e3h"]), "1. e2 e8 2. e3h")


if __name__ == "__main__":
    unittest.main()
