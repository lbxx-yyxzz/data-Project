import ast
import sys
from heapq import heappop, heappush
from itertools import count
from typing import List, TextIO, Tuple


Position = Tuple[int, int]
Grid = List[List[str]]


def a_star_with_stats(
    start: Position,
    end: Position,
    grid: Grid,
    heuristic: str = "manhattan",
) -> Tuple[List[Position], int]:
    """返回最短路径和实际扩展的节点数；无路可走时路径为 []。"""
    if heuristic not in {"manhattan", "zero"}:
        raise ValueError("heuristic must be 'manhattan' or 'zero'")
    if not grid or not grid[0]:
        return [], 0

    rows, cols = len(grid), len(grid[0])
    if any(len(row) != cols for row in grid):
        raise ValueError("grid must be rectangular")

    def valid(pos: Position) -> bool:
        row, col = pos
        return 0 <= row < rows and 0 <= col < cols and grid[row][col] != "X"

    if not valid(start) or not valid(end):
        return [], 0

    def h(pos: Position) -> int:
        if heuristic == "zero":
            return 0
        return abs(pos[0] - end[0]) + abs(pos[1] - end[1])

    # 堆元素：(f, h, 入堆次序, g, 坐标)。次序保证相同分数时结果稳定。
    order = count()
    open_heap = [(h(start), h(start), next(order), 0, start)]
    g_score = {start: 0}
    parent: dict[Position, Position] = {}
    expanded = 0

    while open_heap:
        _, _, _, current_g, current = heappop(open_heap)
        if current_g != g_score[current]:
            continue  # 忽略已经被更短路径替代的旧堆元素

        expanded += 1
        if current == end:
            path = [end]
            while path[-1] != start:
                path.append(parent[path[-1]])
            path.reverse()
            return path, expanded

        row, col = current
        for neighbor in ((row, col + 1), (row + 1, col), (row, col - 1), (row - 1, col)):
            if not valid(neighbor):
                continue
            new_g = current_g + 1
            if new_g < g_score.get(neighbor, float("inf")):
                g_score[neighbor] = new_g
                parent[neighbor] = current
                neighbor_h = h(neighbor)
                heappush(open_heap, (new_g + neighbor_h, neighbor_h, next(order), new_g, neighbor))

    return [], expanded


def a_star_maze(start: Position, end: Position, grid: Grid) -> List[Position]:
    """按题目要求只返回路径坐标列表。"""
    return a_star_with_stats(start, end, grid)[0]


def read_problem_input(stream: TextIO) -> Tuple[Position, Position, Grid]:
    """读取两行坐标及随后的一整个 Python 格式二维列表。"""
    coordinates = []
    for name in ("起点", "终点"):
        if stream.isatty():
            print(f"请输入{name}坐标，如 (0, 0)：", end="", flush=True)
        line = stream.readline()
        if not line:
            raise ValueError(f"缺少{name}坐标")
        try:
            position = ast.literal_eval(line.strip())
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"{name}坐标格式错误") from exc
        if not (isinstance(position, tuple) and len(position) == 2
                and all(type(n) is int for n in position)):
            raise ValueError(f"{name}坐标必须是 (row, col) 整数元组")
        coordinates.append(position)

    if stream.isatty():
        print("请输入二维地图（以 ] 结束）：")
    grid_lines = []
    while True:
        line = stream.readline()
        if not line:
            raise ValueError("地图输入不完整")
        grid_lines.append(line)
        try:
            grid = ast.literal_eval("".join(grid_lines))
        except (SyntaxError, ValueError):
            continue  # 多行列表尚未输入完毕
        if not (isinstance(grid, list) and all(
                isinstance(row, list) and all(isinstance(cell, str) for cell in row)
                for row in grid)):
            raise ValueError("地图必须是字符串组成的二维列表")
        return coordinates[0], coordinates[1], grid


def run_demo() -> None:
    """运行讲义样例，并提供报告可用的搜索节点数。"""
    example_grid = [
        ["S", ".", ".", "X", "."],
        [".", "X", ".", ".", "."],
        [".", "X", ".", "X", "."],
        [".", ".", ".", "X", "E"],
        ["X", "X", ".", ".", "."],
    ]
    start, end = (0, 0), (3, 4)
    path = a_star_maze(start, end, example_grid)
    print("最短路径:", path)
    print("路径代价:", len(path) - 1 if path else "无解")
    for method in ("zero", "manhattan"):
        _, expanded_count = a_star_with_stats(start, end, example_grid, method)
        print(f"h={method}: 扩展节点数 {expanded_count}")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--demo":
        run_demo()
    elif len(sys.argv) == 1:
        try:
            start, end, grid = read_problem_input(sys.stdin)
        except ValueError as exc:
            raise SystemExit(f"输入错误：{exc}") from exc
        print(a_star_maze(start, end, grid))
    else:
        raise SystemExit("用法：python3 problem1_maze.py [--demo]")
