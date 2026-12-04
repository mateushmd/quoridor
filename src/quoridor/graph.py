import math

from quoridor.vec2 import Vec2

class Graph:
    _DIR_TO_SHIFT: dict[tuple[int, int], int] = {
        (1, 0): 0,
        (1, -1): 1,
        (0, -1): 2,
        (-1, -1): 3,
        (-1, 0): 4,
        (-1, 1): 5,
        (0, 1): 6,
        (1, 1): 7
    }

    def __init__(self, dim: Vec2):
        self._dim: Vec2 = dim
        self._bit_map: list[list[int]] = [[ 0 for _ in range(0, dim.x)] for _ in range(0, dim.y)]

    def _check_bit(self, v: Vec2, shift: int) -> bool:
        return self._bit_map[v.y][v.x] >> shift & 1 == 1

    def _set_bit(self, v: Vec2, shift: int, value: bool) -> None:
        mask = 1 << shift
        if value:
            self._bit_map[v.y][v.x] |= mask
        else:
            self._bit_map[v.y][v.x] &= ~mask

    def __is_valid(self, v: Vec2):
        return v.x >= 0 and v.x < self._dim.x and v.y >= 0 and v.y < self._dim.y

    def _check_dif(self, diff: Vec2) -> bool:
        return (diff.x == 0 and diff.y == 0) or (abs(diff.x) > 1 or abs(diff.y) > 1)

    def distance_to_row(self, start: Vec2, target_y: int) -> int | None:
        if start.y == target_y:
            return 0
        bits = self._bit_map
        w = self._dim.x
        seen = {(start.x, start.y)}
        frontier = [(start.x, start.y)]
        dist = 0
        while frontier:
            dist += 1
            nxt: list[tuple[int, int]] = []
            for x, y in frontier:
                b = bits[y][x]
                for shift, nx, ny in ((0, x + 1, y), (2, x, y - 1), (4, x - 1, y), (6, x, y + 1)):
                    if b >> shift & 1 and (nx, ny) not in seen:
                        if ny == target_y:
                            return dist
                        seen.add((nx, ny))
                        nxt.append((nx, ny))
            frontier = nxt
        return None

    def distance_map(self, target_y: int) -> list[list[int]]:
        return self.bfs_distances([(x, target_y) for x in range(self._dim.x)])

    def bfs_distances(self, sources: list[tuple[int, int]]) -> list[list[int]]:
        bits = self._bit_map
        dist = [[-1] * self._dim.x for _ in range(self._dim.y)]
        frontier = list(sources)
        for x, y in frontier:
            dist[y][x] = 0
        d = 0
        while frontier:
            d += 1
            nxt: list[tuple[int, int]] = []
            for x, y in frontier:
                b = bits[y][x]
                for shift, nx, ny in ((0, x + 1, y), (2, x, y - 1), (4, x - 1, y), (6, x, y + 1)):
                    if b >> shift & 1 and dist[ny][nx] < 0:
                        dist[ny][nx] = d
                        nxt.append((nx, ny))
            frontier = nxt
        return dist

    def dim(self) -> Vec2:
        return self._dim

    def has_edge(self, v1: Vec2, v2: Vec2) -> bool:
        diff = v2 - v1

        if self._check_dif(diff):
            return False

        return self.__is_valid(v1) and self.__is_valid(v2) and self._check_bit(v1, self._DIR_TO_SHIFT[(diff.x, diff.y)])

    def set_edge(self, v1: Vec2, v2: Vec2, state: bool) -> bool:
        if not self.__is_valid(v1) or not self.__is_valid(v2):
            return False

        diff = v2 - v1

        if self._check_dif(diff):
            return False

        self._set_bit(v1, self._DIR_TO_SHIFT[(diff.x, diff.y)], state)

        self._set_bit(v2, self._DIR_TO_SHIFT[(-diff.x, -diff.y)], state)

        return True
