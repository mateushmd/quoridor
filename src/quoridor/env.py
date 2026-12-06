from __future__ import annotations

import os
import random
from typing import Any

import gymnasium as gym
import numpy as np

from quoridor import ai
from quoridor.game import Quoridor, Result
from quoridor.vec2 import Vec2

N = 9
W = N - 1

PAWN_OFFSETS: list[tuple[int, int]] = [
    (0, 1), (0, -1), (1, 0), (-1, 0),
    (0, 2), (0, -2), (2, 0), (-2, 0),
    (1, 1), (1, -1), (-1, 1), (-1, -1),
]
N_PAWN = len(PAWN_OFFSETS)
N_ACTIONS = N_PAWN + 2 * W * W
OBS_SIZE = 2 * N * N + 2 * W * W + 4
PLANES_SHAPE = (8, N, N)
WALLS_SHAPE = (12, N, N)
OBS_MODES = ("walls", "planes", "flat")
OBS_SHAPES = {"walls": WALLS_SHAPE, "planes": PLANES_SHAPE, "flat": (OBS_SIZE,)}

MAX_DIST = 20.0
MAX_WALL_EFFECT = 10.0

def _flip_cell_y(y: int, player_i: int) -> int:
    return y if player_i == 0 else N - 1 - y


def _flip_anchor_y(y: int, player_i: int) -> int:
    return y if player_i == 0 else N - y


def encode_observation(game: Quoridor, player_i: int, mode: str = "walls",
                       mask: np.ndarray | None = None) -> np.ndarray:
    if mode == "walls":
        return encode_wall_planes(game, player_i, mask)
    if mode == "planes":
        return encode_planes(game, player_i)
    return encode_flat(game, player_i)


def encode_wall_planes(game: Quoridor, player_i: int, mask: np.ndarray | None = None) -> np.ndarray:
    obs = np.zeros(WALLS_SHAPE, dtype=np.float32)
    obs[:8] = encode_planes(game, player_i)
    if game.get_state() != Result.PLAYING or game.get_turn() != player_i:
        return obs

    if mask is None:
        mask = legal_action_mask(game)
    indices = np.flatnonzero(mask[N_PAWN:])
    walls: list[tuple[Vec2, bool]] = []
    for k in indices:
        horizontal = k < W * W
        r = k % (W * W)
        walls.append((Vec2(r % W + 1, _flip_anchor_y(r // W + 1, player_i)), bool(horizontal)))

    opp_effect = game.wall_effects(walls, 1 - player_i)
    my_effect = game.wall_effects(walls, player_i)
    for k, d_opp, d_me in zip(indices, opp_effect, my_effect):
        horizontal = k < W * W
        r = k % (W * W)
        row, col = r // W, r % W
        obs[8 + (0 if horizontal else 1), row, col] = min(d_opp, MAX_WALL_EFFECT) / MAX_WALL_EFFECT
        obs[10 + (0 if horizontal else 1), row, col] = min(d_me, MAX_WALL_EFFECT) / MAX_WALL_EFFECT
    return obs


def encode_planes(game: Quoridor, player_i: int) -> np.ndarray:
    obs = np.zeros(PLANES_SHAPE, dtype=np.float32)
    opp = 1 - player_i

    for k, p in enumerate((player_i, opp)):
        pos = game.player_positions[p]
        obs[k, _flip_cell_y(pos.y, player_i), pos.x] = 1.0

    for k, walls in enumerate((game.horizontal_walls, game.vertical_walls)):
        for w in walls:
            obs[2 + k, _flip_anchor_y(w.y, player_i) - 1, w.x - 1] = 1.0

    for k, p in enumerate((player_i, opp)):
        dist = np.array(game.graph.distance_map(game.get_goal(p)), dtype=np.float32)
        dist[dist < 0] = MAX_DIST
        dist = np.minimum(dist, MAX_DIST) / MAX_DIST
        obs[4 + k] = dist if player_i == 0 else dist[::-1]

    obs[6] = game.get_walls_left(player_i) / 10.0
    obs[7] = game.get_walls_left(opp) / 10.0
    return obs


def obs_mode_of(model: Any) -> str:
    shape = tuple(model.observation_space.shape)
    for mode, s in OBS_SHAPES.items():
        if s == shape:
            return mode
    raise ValueError(f"unknown observation shape {shape}")


def encode_flat(game: Quoridor, player_i: int) -> np.ndarray:
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    opp = 1 - player_i

    for k, p in enumerate((player_i, opp)):
        pos = game.player_positions[p]
        obs[k * N * N + _flip_cell_y(pos.y, player_i) * N + pos.x] = 1.0

    base = 2 * N * N
    for k, walls in enumerate((game.horizontal_walls, game.vertical_walls)):
        for w in walls:
            y = _flip_anchor_y(w.y, player_i)
            obs[base + k * W * W + (y - 1) * W + (w.x - 1)] = 1.0

    base += 2 * W * W
    obs[base + 0] = game.get_walls_left(player_i) / 10.0
    obs[base + 1] = game.get_walls_left(opp) / 10.0
    obs[base + 2] = min(ai.distance(game, player_i), MAX_DIST) / MAX_DIST
    obs[base + 3] = min(ai.distance(game, opp), MAX_DIST) / MAX_DIST
    return obs


def wall_to_index(anchor: Vec2, horizontal: bool, player_i: int) -> int:
    y = _flip_anchor_y(anchor.y, player_i)
    return N_PAWN + (0 if horizontal else W * W) + (y - 1) * W + (anchor.x - 1)


def legal_action_mask(game: Quoridor) -> np.ndarray:
    player_i = game.get_turn()
    mask = np.zeros(N_ACTIONS, dtype=bool)
    if game.get_state() != Result.PLAYING:
        return mask

    pos = game.player_positions[player_i]
    sign = 1 if player_i == 0 else -1
    for cell in game.legal_moves_view():
        offset = (cell.x - pos.x, (cell.y - pos.y) * sign)
        mask[PAWN_OFFSETS.index(offset)] = True

    for anchor, horizontal in game.legal_walls():
        mask[wall_to_index(anchor, horizontal, player_i)] = True

    return mask


def encode_action(game: Quoridor, action: ai.Action) -> int:
    player_i = game.get_turn()
    if action[0] == "move":
        target, pos = action[2], game.player_positions[player_i]
        sign = 1 if player_i == 0 else -1
        return PAWN_OFFSETS.index((target.x - pos.x, (target.y - pos.y) * sign))
    return wall_to_index(action[1], action[2], player_i)


def decode_action(game: Quoridor, index: int) -> ai.Action:
    player_i = game.get_turn()

    if index < N_PAWN:
        dx, dy = PAWN_OFFSETS[index]
        pos = game.player_positions[player_i]
        target = Vec2(pos.x + dx, pos.y + (dy if player_i == 0 else -dy))
        moves = game.legal_moves_view()
        return ("move", moves.index(target), target)

    index -= N_PAWN
    horizontal = index < W * W
    index %= W * W
    x = index % W + 1
    y = _flip_anchor_y(index // W + 1, player_i)
    return ("wall", Vec2(x, y), horizontal)

def random_action(game: Quoridor, rng: random.Random, move_prob: float = 0.5) -> ai.Action:
    mask = legal_action_mask(game)
    moves = np.flatnonzero(mask[:N_PAWN])
    walls = np.flatnonzero(mask[N_PAWN:]) + N_PAWN
    if len(walls) == 0 or (len(moves) > 0 and rng.random() < move_prob):
        return decode_action(game, int(rng.choice(list(moves))))
    return decode_action(game, int(rng.choice(list(walls))))


def blocker_action(game: Quoridor, threshold: int = 2) -> ai.Action:
    me = game.get_turn()
    opp = 1 - me
    if game.get_walls_left(me) > 0 and ai.distance(game, opp) <= threshold:
        walls = game.legal_walls()
        if walls:
            gains = [o - s for o, s in zip(game.wall_effects(walls, opp), game.wall_effects(walls, me))]
            best = max(range(len(walls)), key=gains.__getitem__)
            if gains[best] > 0:
                anchor, horizontal = walls[best]
                return ("wall", anchor, horizontal)
    return greedy_action(game)


def greedy_action(game: Quoridor) -> ai.Action:
    me = game.get_turn()
    best: ai.Action | None = None
    best_dist = 1 << 30
    for i, cell in enumerate(game.legal_moves_view()):
        _ = game.move(i)
        d = -1 if game.get_state() != Result.PLAYING else ai.distance(game, me)
        _ = game.undo()
        if d < best_dist:
            best_dist, best = d, ("move", i, cell)
    assert best is not None
    return best


_MODEL_CACHE: dict[str, Any] = {}
_MODEL_CACHE_SIZE = 24

def load_model(path: str) -> Any:
    if path in _MODEL_CACHE:
        _MODEL_CACHE[path] = _MODEL_CACHE.pop(path)
    else:
        from sb3_contrib import MaskablePPO
        _MODEL_CACHE[path] = MaskablePPO.load(path, device="cpu")
        while len(_MODEL_CACHE) > _MODEL_CACHE_SIZE:
            del _MODEL_CACHE[next(iter(_MODEL_CACHE))]
    return _MODEL_CACHE[path]


def ppo_action(game: Quoridor, model: Any, deterministic: bool = True) -> ai.Action:
    mask = legal_action_mask(game)
    obs = encode_observation(game, game.get_turn(), obs_mode_of(model), mask)
    index, _ = model.predict(obs, action_masks=mask, deterministic=deterministic)
    return decode_action(game, int(index))


def parse_opponents(spec: str) -> list[tuple[str, float]]:
    result: list[tuple[str, float]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, weight = part.partition(":")
        if name not in ("self", "greedy", "random", "blocker") and not (name.startswith("minimax") and name[7:].isdigit()):
            raise ValueError(f"unknown opponent '{name}' (use self, greedy, blocker, random or minimaxN)")
        result.append((name, float(weight) if weight else 1.0))
    if not result:
        raise ValueError("no opponents given")
    return result

class QuoridorEnv(gym.Env[np.ndarray, int]):
    metadata = {"render_modes": []}

    def __init__(
        self,
        opponents: str = "random",
        snapshot_dir: str | None = None,
        latest_snapshot_prob: float = 0.5,
        shaping: float = 0.05,
        max_plies: int = 200,
        agent_side: int | None = None,
        seed: int | None = None,
        obs_mode: str = "walls",
        scripted_epsilon: float = 0.0,
        opening_plies: int = 0,
    ):
        super().__init__()
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}")
        self.obs_mode = obs_mode
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=OBS_SHAPES[obs_mode], dtype=np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)

        self.opponents = parse_opponents(opponents)
        self.snapshot_dir = snapshot_dir
        self.latest_snapshot_prob = latest_snapshot_prob
        self.shaping = shaping
        self.max_plies = max_plies
        self.fixed_side = agent_side
        self.scripted_epsilon = scripted_epsilon
        self.opening_plies = opening_plies

        self.rng = random.Random(seed)
        self.game = Quoridor()
        self.agent = 0
        self.opponent_name = "random"
        self.opponent_model: Any = None
        self._mask_cache: tuple[tuple[int, int], np.ndarray] | None = None

    def _pick_opponent(self) -> None:
        names = [n for n, _ in self.opponents]
        weights = [w for _, w in self.opponents]
        self.opponent_name = self.rng.choices(names, weights)[0]
        self.opponent_model = None

        if self.opponent_name == "self":
            snapshots = self._snapshots()
            if not snapshots:
                self.opponent_name = "self_warmup"
                return
            if len(snapshots) == 1 or self.rng.random() < self.latest_snapshot_prob:
                path = snapshots[-1]
            else:
                path = self.rng.choice(snapshots[:-1])
            self.opponent_model = load_model(path)

    def _snapshots(self) -> list[str]:
        if self.snapshot_dir is None or not os.path.isdir(self.snapshot_dir):
            return []
        files = [f for f in os.listdir(self.snapshot_dir) if f.endswith(".zip")]
        files.sort(key=lambda f: os.path.getmtime(os.path.join(self.snapshot_dir, f)))
        return [os.path.join(self.snapshot_dir, f) for f in files] 

    def _opponent_action(self) -> ai.Action:
        name = self.opponent_name
        if name == "self":
            return ppo_action(self.game, self.opponent_model, deterministic=False)
        if name not in ("random", "self_warmup") and self.rng.random() < self.scripted_epsilon:
            return random_action(self.game, self.rng, move_prob=0.7)
        if name == "blocker":
            return blocker_action(self.game)
        if name == "greedy":
            return greedy_action(self.game)
        if name.startswith("minimax"):
            action = ai.best_action(self.game, int(name[7:]))
            assert action is not None
            return action
        return random_action(self.game, self.rng)

    def set_opponents(self, spec: str) -> None:
        self.opponents = parse_opponents(spec)

    def _play_opponent(self) -> None:
        if self.game.get_state() == Result.PLAYING:
            _ = ai.apply_action(self.game, self._opponent_action())

    def _potential(self) -> float:
        return float(ai.distance(self.game, 1 - self.agent) - ai.distance(self.game, self.agent))

    def _outcome(self) -> float:
        state = self.game.get_state()
        if state == Result.PLAYING:
            return 0.0
        winner = 0 if state == Result.WHITE else 1
        return 1.0 if winner == self.agent else -1.0

    def _info(self) -> dict[str, Any]:
        return {"opponent": self.opponent_name, "agent_side": self.agent}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)

        self.game = Quoridor()
        self._mask_cache = None
        self.agent = self.fixed_side if self.fixed_side is not None else self.rng.randrange(2)
        self._pick_opponent()

        for _ in range(self.rng.randint(0, self.opening_plies) if self.opening_plies else 0):
            _ = self.game.move(self.rng.randrange(len(self.game.legal_moves_view())))

        if self.game.get_turn() != self.agent:
            self._play_opponent()

        return self._obs(), self._info()

    def step(self, action: int):
        before = self._potential()

        if not self._mask()[int(action)]:
            info = self._info() | {"outcome": -1.0, "illegal": True}
            return self._obs(), -1.0, True, False, info

        _ = ai.apply_action(self.game, decode_action(self.game, int(action)))
        self._play_opponent()

        reward = self._outcome()
        terminated = self.game.get_state() != Result.PLAYING
        truncated = not terminated and self.game.get_ply() >= self.max_plies

        if not terminated and self.shaping:
            reward += self.shaping * (self._potential() - before)

        info = self._info()
        if terminated or truncated:
            info["outcome"] = self._outcome()

        return self._obs(), reward, terminated, truncated, info

    def _obs(self) -> np.ndarray:
        mask = self._mask() if self.obs_mode == "walls" and self.game.get_turn() == self.agent else None
        return encode_observation(self.game, self.agent, self.obs_mode, mask)

    def _mask(self) -> np.ndarray:
        key = (id(self.game), self.game.get_ply())
        if self._mask_cache is None or self._mask_cache[0] != key:
            self._mask_cache = (key, legal_action_mask(self.game))
        return self._mask_cache[1]

    def action_masks(self) -> np.ndarray:
        return self._mask()
