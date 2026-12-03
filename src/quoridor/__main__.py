import multiprocessing
from multiprocessing.pool import AsyncResult, Pool

import pygame
from pygame.typing import Point

from quoridor.game import Quoridor, Result
from quoridor import ai
from quoridor.vec2 import Vec2

CELLS_PER_ROW: int = 9
TILE_SIZE: int = 64
BOARD_SIZE: int = TILE_SIZE * CELLS_PER_ROW
PLAYER_SIZE: int = 32

AI: bool = True
HUMAN: bool = False

AI_DEPTH: int = 4

PLAYERS: list[bool] = [HUMAN, AI]

screen: pygame.Surface | None = None
game = Quoridor()

ai_pool: Pool | None = None
ai_job: AsyncResult | None = None

wait_flag: bool = False
origin_mouse_right: None | Vec2 = None

running = True

def main():
    global screen, ai_pool

    _ = pygame.init()
    screen = pygame.display.set_mode((BOARD_SIZE, BOARD_SIZE))
    pygame.display.set_caption("Quoridor")
    clock = pygame.time.Clock()

    ai_pool = multiprocessing.Pool(processes=1)

    try:
        while running:
            update()
            render()
            _dt = clock.tick(60) / 1000
    finally:
        ai_pool.terminate()
        pygame.quit()

def update_ai() -> None:
    global ai_job

    if ai_job is None:
        assert ai_pool is not None
        ai_job = ai_pool.apply_async(ai.best_action, (game, AI_DEPTH))
        pygame.display.set_caption("Quoridor - AI thinking...")
        return

    if not ai_job.ready():
        return

    action = ai_job.get()
    ai_job = None
    pygame.display.set_caption("Quoridor")
    if action is not None:
        print(f'AI: {action}')
        _ = ai.apply_action(game, action)

def update():
    global running, wait_flag, origin_mouse_right

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    if PLAYERS[game.get_turn()] == AI and game.get_state() == Result.PLAYING:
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
            game.move(legal_moves.index(cell))
    elif place_wall:
        if origin_mouse_right is None and game.in_bounds(cell):
            origin_mouse_right = cell

    wait_flag = move

    if not place_wall and origin_mouse_right is not None:
        wall = wall_from_drag(game, origin_mouse_right, cell)
        if wall is not None:
            _ = game.place_wall(*wall)
        origin_mouse_right = None

    if game.get_state() == Result.WHITE:
        print("WHITE WON!")
    elif game.get_state() == Result.BLACK:
        print("BLACK WON!")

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
