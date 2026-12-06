import argparse
import multiprocessing
import os
import sys
from multiprocessing.pool import AsyncResult, Pool

import pygame
from pygame.typing import Point

from quoridor import ai
from quoridor.game import Quoridor, Result
from quoridor.players import AI_KINDS, KINDS, MatchTask, PlayerSpec, choose_action, play_specs
from quoridor.notation import action_notation, game_record
from quoridor.vec2 import Vec2

CELLS_PER_ROW: int = 9
TILE_SIZE: int = 64
BOARD_SIZE: int = TILE_SIZE * CELLS_PER_ROW
PLAYER_SIZE: int = 32

DEFAULT_MODEL = os.path.join("models", "ppo", "best.zip")

PLAYERS: list[PlayerSpec] = [PlayerSpec("human"), PlayerSpec("minimax")]

screen: pygame.Surface | None = None
game = Quoridor()

ai_pool: Pool | None = None
ai_job: AsyncResult | None = None

wait_flag: bool = False
origin_mouse_right: None | Vec2 = None

running = True
announced_result = False
move_log: list[str] = []

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    g = p.add_argument_group("players (1 = white/red, moves first; 2 = black/blue)")
    for kind in KINDS:
        g.add_argument(f"--{kind}", action="append", type=int, choices=[1, 2], metavar="N",
                       help=f"player N is {kind}")

    g = p.add_argument_group("AI settings (--X1/--X2 override for one player)")
    g.add_argument("--depth", type=int, default=3, help="minimax search depth (default: %(default)s)")
    g.add_argument("--depth1", type=int)
    g.add_argument("--depth2", type=int)
    g.add_argument("--model", default=DEFAULT_MODEL, help="PPO model .zip (default: %(default)s)")
    g.add_argument("--model1")
    g.add_argument("--model2")
    g.add_argument("--stochastic", action="store_true", help="PPO samples its moves instead of taking the best one")

    g = p.add_argument_group("headless matches (no window)")
    g.add_argument("--headless", action="store_true", help="play --games games without a window and print stats")
    g.add_argument("--games", type=int, default=10)
    g.add_argument("--swap", action="store_true", help="players swap colors every other game")
    g.add_argument("--jobs", type=int, default=1, help="games played in parallel (move times get less accurate)")
    g.add_argument("--max-plies", type=int, default=200, help="a game with more plies counts as a draw")
    g.add_argument("--opening-plies", type=int, default=0,
                   help="start each game with N random pawn moves, so deterministic players vary")

    return p.parse_args(argv)


def build_players(args: argparse.Namespace, parser_error) -> list[PlayerSpec]:
    seats: list[str | None] = [None, None]
    for kind in KINDS:
        for n in getattr(args, kind) or []:
            if seats[n - 1] is not None:
                parser_error(f"player {n} is given twice (--{seats[n - 1]}={n} and --{kind}={n})")
            seats[n - 1] = kind

    if seats == [None, None]:
        seats = ["human", "minimax"]
    seats = [s or "human" for s in seats]

    players: list[PlayerSpec] = []
    for i, kind in enumerate(seats):
        n = i + 1
        depth = getattr(args, f"depth{n}") or args.depth
        model = getattr(args, f"model{n}") or args.model
        if kind == "ppo" and not os.path.isfile(model):
            parser_error(f"PPO model '{model}' not found; train one with 'python -m quoridor.train' "
                         f"or pass --model PATH")
        players.append(PlayerSpec(
            kind,
            depth=depth,
            model=model if kind == "ppo" else None,
            deterministic=not args.stochastic,
        ))
    return players

def run_headless(players: list[PlayerSpec], args: argparse.Namespace) -> None:
    names = [f"P1 {players[0].label()}", f"P2 {players[1].label()}"]
    tasks = []
    for i in range(args.games):
        swapped = args.swap and i % 2 == 1
        specs = players[::-1] if swapped else players
        tasks.append(MatchTask((specs[0], specs[1]), args.max_plies, args.opening_plies, seed=i))

    if args.jobs > 1:
        with multiprocessing.Pool(args.jobs) as pool:
            records = pool.map(play_specs, tasks)
    else:
        records = [play_specs(t) for t in tasks]

    wins = [0, 0]
    draws = 0
    think = [0.0, 0.0]
    moves = [0, 0]
    plies = 0
    for i, rec in enumerate(records):
        swapped = args.swap and i % 2 == 1
        seat_of = (lambda color: 1 - color) if swapped else (lambda color: color)
        if rec.winner is None:
            draws += 1
            result = "draw (max plies)"
        else:
            wins[seat_of(rec.winner)] += 1
            result = f"{names[seat_of(rec.winner)]} wins"
        for color in (0, 1):
            think[seat_of(color)] += rec.think_time[color]
            moves[seat_of(color)] += rec.moves[color]
        plies += rec.plies
        white = names[seat_of(0)]
        print(f"game {i + 1:3d}: white={white:<30} {result:<35} ({rec.plies} plies)")

    n = len(records)
    print()
    for p in (0, 1):
        avg = think[p] / moves[p] if moves[p] else 0.0
        print(f"{names[p]:<32} wins {wins[p]:3d}/{n} ({wins[p] / n:.0%})   avg {avg * 1000:.1f} ms/move")
    print(f"{'draws':<32}      {draws:3d}/{n}")
    print(f"{'average game length':<32}      {plies / n:.1f} plies")

def caption(extra: str = "") -> str:
    base = f"Quoridor - red: {PLAYERS[0].label()} vs blue: {PLAYERS[1].label()}"
    return f"{base} - {extra}" if extra else base


def main(argv: list[str] | None = None):
    global screen, ai_pool, PLAYERS

    parser_args = parse_args(argv)
    PLAYERS = build_players(parser_args, lambda msg: sys.exit(f"error: {msg}"))

    if parser_args.headless:
        if any(p.kind == "human" for p in PLAYERS):
            sys.exit("error: --headless needs two AI players, e.g. --minimax=1 --ppo=2")
        run_headless(PLAYERS, parser_args)
        return

    _ = pygame.init()
    screen = pygame.display.set_mode((BOARD_SIZE, BOARD_SIZE))
    pygame.display.set_caption(caption())
    clock = pygame.time.Clock()

    if any(p.kind in AI_KINDS for p in PLAYERS):
        ai_pool = multiprocessing.Pool(processes=1)

    try:
        while running:
            update()
            render()
            _dt = clock.tick(60) / 1000
    finally:
        if ai_pool is not None:
            ai_pool.terminate()
        pygame.quit()

def record(action: tuple, player: int) -> None:
    text = action_notation(action)
    move_log.append(text)
    color = "white" if player == 0 else "black"
    print(f"{len(move_log):3d}. {color:5s} ({PLAYERS[player].label()}): {text}")

def update_ai() -> None:
    global ai_job

    if ai_job is None:
        assert ai_pool is not None
        ai_job = ai_pool.apply_async(choose_action, (PLAYERS[game.get_turn()], game))
        pygame.display.set_caption(caption("AI thinking..."))
        return

    if not ai_job.ready():
        return

    action = ai_job.get()
    ai_job = None
    pygame.display.set_caption(caption())
    player = game.get_turn()
    if ai.apply_action(game, action):
        record(action, player)

def update():
    global running, wait_flag, origin_mouse_right, announced_result

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    if game.get_state() != Result.PLAYING:
        if not announced_result:
            announced_result = True
            winner = "WHITE (red)" if game.get_state() == Result.WHITE else "BLACK (blue)"
            print(f"{winner} WON!")
            print(f"Game record: {game_record(move_log)}")
            pygame.display.set_caption(caption(f"{winner} won"))
        return

    if PLAYERS[game.get_turn()].kind != "human":
        update_ai()
        return

    mouse_buttons = pygame.mouse.get_pressed()
    move = mouse_buttons[0]
    place_wall = mouse_buttons[2]

    mouse_position = pygame.mouse.get_pos()
    cell =  Vec2(mouse_position[0] // TILE_SIZE, CELLS_PER_ROW - mouse_position[1] // TILE_SIZE - 1)

    legal_moves = game.get_current_legal_moves()

    if (not wait_flag and move):
        if cell in legal_moves:
            index = legal_moves.index(cell)
            player = game.get_turn()
            if game.move(index):
                record(("move", index, cell), player)
    elif place_wall:
        if origin_mouse_right is None and game.in_bounds(cell):
            origin_mouse_right = cell

    wait_flag = move

    if not place_wall and origin_mouse_right is not None:
        wall = wall_from_drag(game, origin_mouse_right, cell)
        if wall is not None:
            player = game.get_turn()
            if game.place_wall(*wall):
                record(("wall", wall[0], wall[1]), player)
        origin_mouse_right = None

def render():
    assert screen is not None
    _ = screen.fill("gray20")
    draw_board()
    pygame.display.flip()

def draw_board():
    assert screen is not None
    for i in range(0, 9):
        _ = pygame.draw.line(screen, "black", [TILE_SIZE * i, 0], [TILE_SIZE * i, BOARD_SIZE], 3)
        _ = pygame.draw.line(screen, "black", [0, TILE_SIZE * i], [BOARD_SIZE, TILE_SIZE * i], 3)

    _ = pygame.draw.circle(screen, "red", cell_center_to_pixel(game.player_positions[0]), PLAYER_SIZE / 2)
    _ = pygame.draw.circle(screen, "blue", cell_center_to_pixel(game.player_positions[1]), PLAYER_SIZE / 2)

    for wall in game.horizontal_walls:
        _ = pygame.draw.line(screen, "aqua", grid_to_pixel(wall - Vec2(1, 0)), grid_to_pixel(wall + Vec2(1, 0)), 10)

    for wall in game.vertical_walls:
        _ = pygame.draw.line(screen, "aqua", grid_to_pixel(wall - Vec2(0, 1)), grid_to_pixel(wall + Vec2(0, 1)), 10)

def cell_center_to_pixel(pos: Vec2) -> Point:
    return [pos.x * TILE_SIZE + TILE_SIZE / 2, BOARD_SIZE - (pos.y * TILE_SIZE + TILE_SIZE / 2)]

def grid_to_pixel(pos: Vec2) -> Point:
    return [pos.x * TILE_SIZE, BOARD_SIZE - pos.y * TILE_SIZE]

def wall_from_drag(game: Quoridor, a: Vec2, b: Vec2) -> tuple[Vec2, bool] | None:
    d = b - a
    if abs(d.x) + abs(d.y) != 1:
        return None

    if d.x != 0:
        return Vec2(max(a.x, b.x), min(a.y + 1, game.get_dim().y - 1)), True

    return Vec2(min(a.x + 1, game.get_dim().x - 1), max(a.y, b.y)), False


if __name__ == "__main__":
    main()
