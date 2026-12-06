from typing import Any

FILES = "abcdefghi"


def square(x: int, y: int) -> str:
    return f"{FILES[x]}{y + 1}"


def action_notation(action: tuple[Any, ...]) -> str:
    if action[0] == "move":
        target = action[2]
        return square(target.x, target.y)
    anchor, horizontal = action[1], action[2]
    return square(anchor.x - 1, anchor.y - 1) + ("h" if horizontal else "v")


def game_record(moves: list[str]) -> str:
    pairs = [" ".join(moves[i:i + 2]) for i in range(0, len(moves), 2)]
    return " ".join(f"{n}. {pair}" for n, pair in enumerate(pairs, 1))
