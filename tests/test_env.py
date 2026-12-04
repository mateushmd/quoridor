import random
import unittest

import numpy as np

from quoridor import ai
from quoridor.env import (
    MAX_DIST, MAX_WALL_EFFECT, N_PAWN, OBS_SIZE, PLANES_SHAPE, WALLS_SHAPE, QuoridorEnv,
    decode_action, encode_action, encode_planes, encode_wall_planes, legal_action_mask,
    random_action, wall_to_index,
)
from quoridor.game import Quoridor, Result
from quoridor.vec2 import Vec2


def random_positions(n_games: int, max_plies: int, seed: int = 0):
    rng = random.Random(seed)
    for _ in range(n_games):
        game = Quoridor()
        for _ in range(max_plies):
            if game.get_state() != Result.PLAYING:
                break
            yield game
            _ = ai.apply_action(game, random_action(game, rng, move_prob=0.4))


class TestLegality(unittest.TestCase):
    def test_legal_walls_match_brute_force(self):
        for game in random_positions(15, 60):
            expected = []
            for y in range(1, 9):
                for x in range(1, 9):
                    for h in (True, False):
                        if game.place_wall(Vec2(x, y), h):
                            _ = game.undo()
                            expected.append(((x, y), h))
            got = [((a.x, a.y), h) for a, h in game.legal_walls()]
            self.assertEqual(sorted(got), sorted(expected))

    def test_mask_decode_roundtrip(self):
        for game in random_positions(15, 60, seed=1):
            mask = legal_action_mask(game)
            self.assertEqual(mask[:N_PAWN].sum(), len(game.legal_moves_view()))
            for index in np.flatnonzero(mask):
                action = decode_action(game, int(index))
                if action[0] == "wall":
                    self.assertEqual(wall_to_index(action[1], action[2], game.get_turn()), index)
                self.assertTrue(ai.apply_action(game, action), f"masked action {index} was illegal")
                _ = game.undo()

    def test_black_sees_mirrored_board(self):
        game = Quoridor()
        white = decode_action(game, 0)
        self.assertEqual(white[2], Vec2(4, 1))
        _ = ai.apply_action(game, white)
        black = decode_action(game, 0)
        self.assertEqual(black[2], Vec2(4, 7))


class TestPlanes(unittest.TestCase):
    def test_distance_map_matches_bfs(self):
        for game in random_positions(10, 60, seed=2):
            for p in (0, 1):
                dmap = game.graph.distance_map(game.get_goal(p))
                for y in range(9):
                    for x in range(9):
                        d = game.graph.distance_to_row(Vec2(x, y), game.get_goal(p))
                        self.assertEqual(dmap[y][x], -1 if d is None else d)

    def test_planes_perspective(self):
        for game in random_positions(10, 60, seed=3):
            for p in (0, 1):
                obs = encode_planes(game, p)
                self.assertEqual(obs.shape, PLANES_SHAPE)
                for k, who in enumerate((p, 1 - p)):
                    pos = game.player_positions[who]
                    y = pos.y if p == 0 else 8 - pos.y
                    self.assertEqual(obs[k, y, pos.x], 1.0)
                    self.assertEqual(obs[k].sum(), 1.0)
                    expected = min(ai.distance(game, who), MAX_DIST) / MAX_DIST
                    self.assertAlmostEqual(float(obs[4 + k, y, pos.x]), expected, places=6)
                self.assertTrue((obs[4, 8] == 0).all())
                walls = len(game.horizontal_walls) + len(game.vertical_walls)
                self.assertEqual(obs[2:4].sum(), walls)

    def test_start_position_is_symmetric(self):
        game = Quoridor()
        np.testing.assert_array_equal(encode_planes(game, 0), encode_planes(game, 1))


class TestWallEffects(unittest.TestCase):
    def test_wall_effects_match_placing_the_wall(self):
        for game in random_positions(8, 50, seed=4):
            walls = game.legal_walls()
            for p in (0, 1):
                before = ai.distance(game, p)
                for (anchor, h), effect in zip(walls, game.wall_effects(walls, p)):
                    for a, b in game._wall_edges(anchor, h):
                        game.graph.set_edge(a, b, False)
                    after = ai.distance(game, p)
                    for a, b in game._wall_edges(anchor, h):
                        game.graph.set_edge(a, b, True)
                    self.assertEqual(effect, after - before, (anchor, h, p))

    def test_wall_planes_match_effects_for_both_colors(self):
        for game in random_positions(8, 50, seed=5):
            p = game.get_turn()
            obs = encode_wall_planes(game, p)
            self.assertEqual(obs.shape, WALLS_SHAPE)
            np.testing.assert_array_equal(obs[:8], encode_planes(game, p))
            walls = game.legal_walls()
            for (anchor, h), d_opp, d_me in zip(walls, game.wall_effects(walls, 1 - p), game.wall_effects(walls, p)):
                k = wall_to_index(anchor, h, p) - N_PAWN
                row, col, plane = (k % 64) // 8, k % 8, 0 if h else 1
                self.assertAlmostEqual(float(obs[8 + plane, row, col]), min(d_opp, MAX_WALL_EFFECT) / MAX_WALL_EFFECT, places=6)
                self.assertAlmostEqual(float(obs[10 + plane, row, col]), min(d_me, MAX_WALL_EFFECT) / MAX_WALL_EFFECT, places=6)

    def test_encode_action_inverts_decode(self):
        for game in random_positions(10, 60, seed=6):
            for index in np.flatnonzero(legal_action_mask(game)):
                self.assertEqual(encode_action(game, decode_action(game, int(index))), index)
            action = ai.best_action(game, 1)
            self.assertTrue(legal_action_mask(game)[encode_action(game, action)])


class TestEnv(unittest.TestCase):
    def test_sb3_env_checker(self):
        from stable_baselines3.common.env_checker import check_env
        for mode, shape in (("walls", WALLS_SHAPE), ("planes", PLANES_SHAPE), ("flat", (OBS_SIZE,))):
            env = QuoridorEnv(opponents="random", seed=0, obs_mode=mode)
            self.assertEqual(env.observation_space.shape, shape)
            check_env(env, warn=True)

    def test_openings_and_opponent_switch(self):
        env = QuoridorEnv(opponents="greedy", seed=1, opening_plies=6)
        for _ in range(5):
            _, _ = env.reset()
            self.assertEqual(env.game.get_turn(), env.agent)
        env.set_opponents("minimax1")
        _, info = env.reset()
        self.assertEqual(info["opponent"], "minimax1")

    def test_episodes_finish(self):
        env = QuoridorEnv(opponents="greedy:1,random:1", seed=0)
        rng = np.random.default_rng(0)
        for _ in range(10):
            _, _ = env.reset()
            done = False
            while not done:
                legal = np.flatnonzero(env.action_masks())
                _, _, terminated, truncated, info = env.step(int(rng.choice(legal)))
                done = terminated or truncated
            self.assertIn(info["outcome"], (-1.0, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
