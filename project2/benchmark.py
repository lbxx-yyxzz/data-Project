"""实验二报告的计时对照；运行 python3 benchmark.py。"""

import platform
import statistics
import timeit

from problem1_maze import a_star_with_stats
from problem2_weighted import a_star_weighted_with_stats
from problem4_treasures import distance_matrix, solve_game


MAZE = [
    ["S", ".", ".", "X", "."],
    [".", "X", ".", ".", "."],
    [".", "X", ".", "X", "."],
    [".", ".", ".", "X", "E"],
    ["X", "X", ".", ".", "."],
]
WEIGHTED = [
    ["S", 1, 1, 8, 1],
    [1, 8, 3, 1, 1],
    [1, 8, 1, 8, 1],
    [1, 1, 1, 8, 1],
    [8, 8, 1, 1, "E"],
]


def main() -> None:
    distances = distance_matrix()
    cases = [
        ("题一 h=0", lambda: a_star_with_stats((0, 0), (3, 4), MAZE, "zero")),
        ("题一 曼哈顿", lambda: a_star_with_stats((0, 0), (3, 4), MAZE, "manhattan")),
        ("题二 h=0", lambda: a_star_weighted_with_stats((0, 0), (4, 4), WEIGHTED, "zero")),
        ("题二 修正下界", lambda: a_star_weighted_with_stats((0, 0), (4, 4), WEIGHTED)),
        ("题四 Minimax H=4", lambda: solve_game(4, distances, "minimax")),
        ("题四 Alpha-Beta 默认 H=4", lambda: solve_game(4, distances)),
        ("题四 Alpha-Beta 即时收益排序 H=4", lambda: solve_game(4, distances, order="gain_first")),
    ]
    print(f"Python {platform.python_version()} | {platform.platform()}")
    print("每组调用 1000 次，重复 7 组，取单次耗时中位数；题四距离矩阵预先计算。")
    for name, operation in cases:
        operation()  # 预热一次，避免首次调用影响计时
        times = timeit.repeat(operation, number=1000, repeat=7)
        microseconds = statistics.median(times) * 1000
        print(f"{name}: {microseconds:.2f} μs/次")


if __name__ == "__main__":
    main()
