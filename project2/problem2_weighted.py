import ast
import sys
from heapq import heappop, heappush
from itertools import count
from typing import List, TextIO, Tuple, Union


Position = Tuple[int, int]
Cell = Union[int, str]
Grid = List[List[Cell]]


def entry_cost(cell: Cell) -> Union[int, None]:
    """返回进入该格的代价；X 不可通行。"""
    if cell == "X":
        return None
    if cell == "E":
        return 0
    if cell == "S":
        return 1
    if isinstance(cell, bool):
        raise ValueError("地形代价必须是非负整数")
    try:
        cost = int(cell)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"未知地形：{cell!r}") from exc
    if cost < 0 or str(cost) != str(cell).strip():
        raise ValueError(f"地形代价必须是非负整数：{cell!r}")
    return cost


def a_star_weighted_with_stats(
    start: Position,
    end: Position,
    grid: Grid,
    heuristic: str = "safe_manhattan",
) -> Tuple[int, List[Position], int]:
    """返回 (最小代价, 路径, 扩展节点数)。"""
    if heuristic not in {"safe_manhattan", "zero"}:
        raise ValueError("heuristic must be 'safe_manhattan' or 'zero'")
    if not grid or not grid[0]:
        return -1, [], 0

    rows, cols = len(grid), len(grid[0])
    if any(len(row) != cols for row in grid):
        raise ValueError("地图必须是矩形")
    costs = [[entry_cost(cell) for cell in row] for row in grid]

    def valid(pos: Position) -> bool:
        row, col = pos
        return 0 <= row < rows and 0 <= col < cols and costs[row][col] is not None

    if not valid(start) or not valid(end):
        return -1, [], 0

    # 最后一步进入 E 的代价为 0；其余至少 d-1 步才需支付地形代价。
    non_end_costs = [
        costs[row][col]
        for row in range(rows)
        for col in range(cols)
        if costs[row][col] is not None and (row, col) != end
    ]
    min_cost = min(non_end_costs, default=0)

    def h(pos: Position) -> int:
        if heuristic == "zero":
            return 0
        distance = abs(pos[0] - end[0]) + abs(pos[1] - end[1])
        return max(0, distance - 1) * min_cost

    order = count()
    open_heap = [(h(start), h(start), next(order), 0, start)]
    g_score = {start: 0}
    parent: dict[Position, Position] = {}
    expanded = 0

    while open_heap:
        _, _, _, current_g, current = heappop(open_heap)
        if current_g != g_score[current]:
            continue  # 堆中可能残留同一坐标的旧代价
        expanded += 1

        if current == end:
            path = [end]
            while path[-1] != start:
                path.append(parent[path[-1]])
            path.reverse()
            return current_g, path, expanded

        row, col = current
        for neighbor in ((row, col + 1), (row + 1, col), (row, col - 1), (row - 1, col)):
            if not valid(neighbor):
                continue
            nr, nc = neighbor
            new_g = current_g + costs[nr][nc]
            if new_g < g_score.get(neighbor, float("inf")):
                g_score[neighbor] = new_g
                parent[neighbor] = current
                neighbor_h = h(neighbor)
                heappush(open_heap, (new_g + neighbor_h, neighbor_h, next(order), new_g, neighbor))

    return -1, [], expanded


def a_star_weighted(start: Position, end: Position, grid: Grid) -> int:
    """按题目要求只返回最小总代价，或在无解时返回 -1。"""
    return a_star_weighted_with_stats(start, end, grid)[0]


class _MapSymbols(ast.NodeTransformer):
    """将题目样例中未加引号的 S/E/X 转成安全的字符串常量。"""

    def visit_Name(self, node: ast.Name) -> ast.Constant:
        if node.id not in {"S", "E", "X"}:
            raise ValueError(f"未知地图符号：{node.id}")
        return ast.copy_location(ast.Constant(node.id), node)


def read_problem_input(stream: TextIO) -> Tuple[Position, Position, Grid]:
    coordinates = []
    for name in ("起点", "终点"):
        if stream.isatty():
            print(f"请输入{name}坐标，如 (0, 0)：", end="", flush=True)
        line = stream.readline()
        if not line:
            raise ValueError(f"缺少{name}坐标")
        try:
            pos = ast.literal_eval(line.strip())
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"{name}坐标格式错误") from exc
        if not (isinstance(pos, tuple) and len(pos) == 2
                and all(type(n) is int for n in pos)):
            raise ValueError(f"{name}坐标必须是 (row, col) 整数元组")
        coordinates.append(pos)

    if stream.isatty():
        print("请输入二维地图（以 ] 结束）：")
    grid_lines = []
    while True:
        line = stream.readline()
        if not line:
            raise ValueError("地图输入不完整")
        grid_lines.append(line)
        try:
            tree = ast.parse("".join(grid_lines), mode="eval")
        except SyntaxError:
            continue  # 多行列表尚未输入完毕
        try:
            grid = ast.literal_eval(_MapSymbols().visit(tree))
        except (TypeError, ValueError) as exc:
            raise ValueError("地图格式错误") from exc
        if not (isinstance(grid, list) and all(isinstance(row, list) for row in grid)):
            raise ValueError("地图必须是二维列表")
        return coordinates[0], coordinates[1], grid


def run_demo() -> None:
    example_grid = [
        ["S", 1, 1, 8, 1],
        [1, 8, 3, 1, 1],
        [1, 8, 1, 8, 1],
        [1, 1, 1, 8, 1],
        [8, 8, 1, 1, "E"],
    ]
    start, end = (0, 0), (4, 4)
    cost, path, expanded = a_star_weighted_with_stats(start, end, example_grid)
    print("最小总代价:", cost)
    print("路径:", path)
    print("累计代价:", [sum(entry_cost(example_grid[r][c]) for r, c in path[1:i+1])
                       for i in range(len(path))])
    print("safe_manhattan 扩展节点数:", expanded)
    print("h=0 扩展节点数:", a_star_weighted_with_stats(start, end, example_grid, "zero")[2])


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--demo":
        run_demo()
    elif len(sys.argv) == 1:
        try:
            start, end, grid = read_problem_input(sys.stdin)
            print(a_star_weighted(start, end, grid))
        except ValueError as exc:
            raise SystemExit(f"输入错误：{exc}") from exc
    else:
        raise SystemExit("用法：python3 problem2_weighted.py [--demo]")
