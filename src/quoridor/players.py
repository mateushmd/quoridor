from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable

from quoridor import ai
from quoridor.env import blocker_action, greedy_action, load_model, ppo_action, random_action
from quoridor.game import Quoridor, Result

Agent = Callable[[Quoridor], ai.Action]

AI_KINDS = ("minimax", "ppo", "greedy", "blocker", "random")
KINDS = ("human",) + AI_KINDS


@dataclass(frozen=True)
class PlayerSpec:
    kind: str
    depth: int = 3
    model: str | None = None
    deterministic: bool = True

    def label(self) -> str:
        if self.kind == "minimax":
            return f"minimax(d={self.depth})"
        if self.kind == "ppo":
            return f"ppo({self.model})"
        return self.kind


_rng = random.Random()


def choose_action(spec: PlayerSpec, game: Quoridor) -> ai.Action:
    if spec.kind == "minimax":
        action = ai.best_action(game, spec.depth)
    elif spec.kind == "ppo":
        assert spec.model is not None, "ppo player needs a model path"
        action = ppo_action(game, load_model(spec.model), spec.deterministic)
    elif spec.kind == "greedy":
        action = greedy_action(game)
    elif spec.kind == "blocker":
        action = blocker_action(game)
    elif spec.kind == "random":
        action = random_action(game, _rng)
    else:
        raise ValueError(f"{spec.kind} is not an AI player")
    assert action is not None
    return action


def make_agent(spec: PlayerSpec) -> Agent:
    if spec.kind == "ppo" and spec.model is not None:
        _ = load_model(spec.model)
    return lambda game: choose_action(spec, game)


@dataclass
class GameRecord:
    winner: int | None
    plies: int
    think_time: list[float]    
    moves: list[int]           


def play_game(agents: list[Agent], max_plies: int = 200, opening_plies: int = 0,
              seed: int | None = None) -> GameRecord:
    game = Quoridor()
    think = [0.0, 0.0]
    moves = [0, 0]

    rng = random.Random(seed)
    for _ in range(opening_plies):
        legal = game.legal_moves_view()
        _ = game.move(rng.randrange(len(legal)))

    while game.get_state() == Result.PLAYING and game.get_ply() < max_plies:
        p = game.get_turn()
        start = time.perf_counter()
        action = agents[p](game)
        think[p] += time.perf_counter() - start
        moves[p] += 1
        if not ai.apply_action(game, action):
            raise RuntimeError(f"player {p} chose an illegal action: {action}")

    state = game.get_state()
    winner = None if state == Result.PLAYING else (0 if state == Result.WHITE else 1)
    return GameRecord(winner, game.get_ply(), think, moves)


@dataclass(frozen=True)
class MatchTask:
    specs: tuple[PlayerSpec, PlayerSpec]
    max_plies: int = 200
    opening_plies: int = 0
    seed: int | None = None


def play_specs(task: MatchTask) -> GameRecord:
    agents = [make_agent(s) for s in task.specs]
    return play_game(agents, task.max_plies, task.opening_plies, task.seed)
