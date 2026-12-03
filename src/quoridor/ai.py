from collections import deque
import math
from typing import Any

from quoridor.game import Quoridor, Result
from quoridor.vec2 import Vec2

Action = tuple[Any, ...]

WIN_SCORE = 10_000

REPETITION_SCORE = -30.0

_DIRECTIONS = [Vec2(1, 0), Vec2(-1, 0), Vec2(0, 1), Vec2(0, -1)]


def shortest_path(game: Quoridor, player_i: int) -> list[Vec2] | None:
    graph = game.graph
    dim = game.get_dim()
    start = game.player_positions[player_i]
    goal = game.get_goal(player_i)

    parent: dict[tuple[int, int], tuple[int, int] | None] = {(start.x, start.y): None}
    queue = deque([start])

    while queue:
        cur = queue.popleft()
        if cur.y == goal:
            path: list[Vec2] = []
            key: tuple[int, int] | None = (cur.x, cur.y)
            while key is not None:
                path.append(Vec2(*key))
                key = parent[key]
            path.reverse()
            return path

        for d in _DIRECTIONS:
            nxt = cur + d
            key = (nxt.x, nxt.y)
            if 0 <= nxt.x < dim.x and 0 <= nxt.y < dim.y and key not in parent and graph.has_edge(cur, nxt):
                parent[key] = (cur.x, cur.y)
                queue.append(nxt)

    return None


def distance(game: Quoridor, player_i: int) -> int:
    d = game.graph.distance_to_row(game.player_positions[player_i], game.get_goal(player_i))
    return d if d is not None else 1_000


def evaluate(game: Quoridor, me: int, ply: int) -> float:
    """Heuristic score of the position from `me`'s point of view."""
    state = game.get_state()
    if state != Result.PLAYING:
        winner = 0 if state == Result.WHITE else 1
        return WIN_SCORE - ply if winner == me else -WIN_SCORE + ply

    opp = 1 - me
    my_dist = distance(game, me)
    opp_dist = distance(game, opp)

    score = 10.0 * (opp_dist - my_dist)
    score += 1.0 * (game.get_walls_left(me) - game.get_walls_left(opp))
    score += 5.0 if game.get_turn() == me else -5.0
    return score


def _candidate_walls(game: Quoridor, prune: bool) -> list[tuple[Vec2, bool]]:
    dim = game.get_dim()
    player_i = game.get_turn()
    if game.get_walls_left(player_i) <= 0:
        return []

    if not prune:
        anchors = [(x, y) for y in range(1, dim.y) for x in range(1, dim.x)]
    else:
        cells: list[Vec2] = []
        opp_path = shortest_path(game, 1 - player_i)
        if opp_path is not None:
            cells.extend(opp_path)
        cells.extend(game.player_positions)

        anchors_set: set[tuple[int, int]] = set()
        for c in cells:
            for dx in (0, 1):
                for dy in (0, 1):
                    ax, ay = c.x + dx, c.y + dy
                    if 1 <= ax < dim.x and 1 <= ay < dim.y:
                        anchors_set.add((ax, ay))
        anchors = sorted(anchors_set)

    return [(Vec2(x, y), horizontal) for x, y in anchors for horizontal in (True, False)]


def generate_actions(game: Quoridor, prune_walls: bool = True) -> list[Action]:
    me = game.get_turn()
    goal = game.get_goal(me)

    moves: list[Action] = [("move", i, cell) for i, cell in enumerate(game.legal_moves_view())]
    moves.sort(key=lambda a: abs(a[2].y - goal))

    walls: list[Action] = [("wall", anchor, h) for anchor, h in _candidate_walls(game, prune_walls)]
    return moves + walls


def apply_action(game: Quoridor, action: Action) -> bool:
    if action[0] == "move":
        return game.move(action[1])
    return game.place_wall(action[1], action[2])


def minimax(
    game: Quoridor,
    depth: int,
    alpha: float,
    beta: float,
    me: int,
    ply: int = 0,
    prune_walls: bool = True,
) -> float:
    if game.get_state() == Result.PLAYING and game.position_repetitions() > 1:
        return REPETITION_SCORE

    if depth == 0 or game.get_state() != Result.PLAYING:
        return evaluate(game, me, ply)

    maximizing = game.get_turn() == me

    if maximizing:
        best = -math.inf
        for action in generate_actions(game, prune_walls):
            if not apply_action(game, action):
                continue
            value = minimax(game, depth - 1, alpha, beta, me, ply + 1, prune_walls)
            _ = game.undo()
            best = max(best, value)
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best
    else:
        best = math.inf
        for action in generate_actions(game, prune_walls):
            if not apply_action(game, action):
                continue
            value = minimax(game, depth - 1, alpha, beta, me, ply + 1, prune_walls)
            _ = game.undo()
            best = min(best, value)
            beta = min(beta, best)
            if alpha >= beta:
                break
        return best


def best_action(game: Quoridor, depth: int = 3, prune_walls: bool = True) -> Action | None:
    if game.get_state() != Result.PLAYING:
        return None

    me = game.get_turn()
    best: Action | None = None
    best_value = -math.inf
    alpha, beta = -math.inf, math.inf

    for action in generate_actions(game, prune_walls):
        if not apply_action(game, action):
            continue
        value = minimax(game, depth - 1, alpha, beta, me, 1, prune_walls)
        _ = game.undo()
        if value > best_value:
            best_value, best = value, action
        alpha = max(alpha, best_value)

    return best
