"""实验二·题目四：A* 距离矩阵 + Minimax / Alpha-Beta 宝藏分配。

直接运行后输入 H=2 或 H=4，输出 A 的最优首步和收益差。
运行 --demo 可查看 6x6 距离矩阵、两种算法的结果和搜索开销。
"""

import json
import re
import sys
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import inf
from typing import Dict, List, Optional, Tuple


Position = Tuple[int, int]
LABELS = ("A", "B", "T1", "T2", "T3", "T4")
TREASURES = ("T1", "T2", "T3", "T4")
VALUES = {"T1": 9, "T2": 6, "T3": 7, "T4": 7}
MAP = [
    ["A", 1, 1, "X", 2, 1, "T1"],
    [1, "X", 6, "X", 1, "X", 1],
    [1, 1, "T2", 1, 1, 1, 1],
    ["X", 1, "X", 8, "X", 1, "X"],
    [1, 1, 1, 1, "T3", 1, 1],
    [1, "X", 9, "X", 1, "X", 1],
    ["T4", 1, 1, "X", 1, 1, "B"],
]
POSITIONS = {
    str(cell): (row, col)
    for row, cells in enumerate(MAP)
    for col, cell in enumerate(cells)
    if isinstance(cell, str) and cell != "X"
}


def entry_cost(position: Position) -> Optional[int]:
    """X 不能进入；A、B、宝藏所在格的进入代价都是 1。"""
    row, col = position
    cell = MAP[row][col]
    if cell == "X":
        return None
    return cell if isinstance(cell, int) else 1


def astar_distance(start: Position, goal: Position) -> int:
    """四方向 A*；每条边的代价等于进入目标格的代价。"""
    if start == goal:
        return 0

    def heuristic(pos: Position) -> int:
        # 全部可通行格的进入代价至少为 1，因此曼哈顿距离可采纳。
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    order = count()
    heap = [(heuristic(start), next(order), 0, start)]
    best_cost = {start: 0}
    while heap:
        _, _, cost, current = heappop(heap)
        if cost != best_cost[current]:
            continue
        if current == goal:
            return cost

        row, col = current
        for neighbor in ((row, col + 1), (row + 1, col), (row, col - 1), (row - 1, col)):
            nr, nc = neighbor
            if not (0 <= nr < len(MAP) and 0 <= nc < len(MAP[0])):
                continue
            step_cost = entry_cost(neighbor)
            if step_cost is None:
                continue
            new_cost = cost + step_cost
            if new_cost < best_cost.get(neighbor, inf):
                best_cost[neighbor] = new_cost
                heappush(heap, (new_cost + heuristic(neighbor), next(order), new_cost, neighbor))
    return inf


def distance_matrix() -> Dict[str, Dict[str, int]]:
    """按 A、B、T1、T2、T3、T4 的顺序计算全部有向距离。"""
    return {
        source: {target: astar_distance(POSITIONS[source], POSITIONS[target])
                 for target in LABELS}
        for source in LABELS
    }


@dataclass(frozen=True)
class GameState:
    pos_a: str
    pos_b: str
    remaining: Tuple[str, ...]
    score_a: int
    score_b: int
    player: str

    @property
    def utility(self) -> int:
        return self.score_a - self.score_b


INITIAL_STATE = GameState("A", "B", TREASURES, 0, 0, "A")


def take_treasure(state: GameState, target: str, distances: Dict[str, Dict[str, int]]) -> GameState:
    """玩家走最小代价路径取宝，经过其他宝藏不自动收集。"""
    if target not in state.remaining:
        raise ValueError(f"宝藏 {target} 已被取走")
    position = state.pos_a if state.player == "A" else state.pos_b
    travel_cost = distances[position][target]
    if travel_cost == inf:
        raise ValueError(f"从 {position} 无法到达 {target}")
    gain = VALUES[target] - travel_cost
    remaining = tuple(item for item in state.remaining if item != target)
    if state.player == "A":
        return GameState(target, state.pos_b, remaining,
                         state.score_a + gain, state.score_b, "B")
    return GameState(state.pos_a, target, remaining,
                     state.score_a, state.score_b + gain, "A")


@dataclass
class SearchStats:
    visited_nodes: int = 0
    evaluated_states: int = 0
    cutoffs: int = 0
    pruned_children: int = 0


def solve_game(
    depth: int,
    distances: Dict[str, Dict[str, int]],
    algorithm: str = "alpha_beta",
    order: str = "left_to_right",
) -> Tuple[dict, SearchStats]:
    """返回最优首步与收益差；可选 Minimax 或 Alpha-Beta。"""
    if depth < 0:
        raise ValueError("搜索深度不能为负数")
    if algorithm not in ("minimax", "alpha_beta"):
        raise ValueError("algorithm 必须是 minimax 或 alpha_beta")
    if order not in ("left_to_right", "right_to_left", "gain_first"):
        raise ValueError("order 必须是 left_to_right、right_to_left 或 gain_first")
    stats = SearchStats()

    def search(state: GameState, steps_left: int, alpha: float, beta: float) -> Tuple[int, Optional[str]]:
        stats.visited_nodes += 1
        if steps_left == 0 or not state.remaining:
            stats.evaluated_states += 1
            return state.utility, None

        maximizing = state.player == "A"
        position = state.pos_a if maximizing else state.pos_b
        if order == "gain_first":
            # 两位玩家都优先尝试对自己即时收益较高的宝藏，以便尽早收紧搜索边界。
            targets = tuple(sorted(state.remaining,
                                   key=lambda target: VALUES[target] - distances[position][target],
                                   reverse=True))
        else:
            targets = state.remaining if order == "left_to_right" else tuple(reversed(state.remaining))
        best_value = -inf if maximizing else inf
        best_target = None
        for index, target in enumerate(targets):
            if distances[position][target] == inf:
                continue
            next_state = take_treasure(state, target, distances)
            value, _ = search(next_state, steps_left - 1, alpha, beta)
            if best_target is None or (value > best_value if maximizing else value < best_value):
                best_value, best_target = value, target

            if algorithm == "alpha_beta":
                if maximizing:
                    alpha = max(alpha, best_value)
                else:
                    beta = min(beta, best_value)
                if alpha >= beta:
                    remaining_children = len(targets) - index - 1
                    if remaining_children:
                        stats.cutoffs += 1
                        stats.pruned_children += remaining_children
                    break

        if best_target is None:
            stats.evaluated_states += 1
            return state.utility, None
        return best_value, best_target

    value, target = search(INITIAL_STATE, depth, -inf, inf)
    return {"best_target": target, "best_value": value}, stats


def format_matrix(distances: Dict[str, Dict[str, int]]) -> str:
    lines = ["".join(f"{label:>5}" for label in ("", *LABELS))]
    for source in LABELS:
        lines.append("".join(f"{value:>5}" for value in (source, *(distances[source][target] for target in LABELS))))
    return "\n".join(lines)


def parse_depth(text: str) -> int:
    match = re.fullmatch(r"\s*(?:H\s*=\s*)?(\d+)\s*", text, re.IGNORECASE)
    if not match:
        raise ValueError("请输入 H=2、H=4 或直接输入 2、4")
    depth = int(match.group(1))
    if depth not in (2, 4):
        raise ValueError("本题要求的搜索深度为 2 或 4")
    return depth


def run_demo(distances: Dict[str, Dict[str, int]]) -> None:
    print("距离矩阵（行=出发点，列=目的地）：")
    print(format_matrix(distances))
    for depth in (2, 4):
        print(f"\nH={depth}：")
        for algorithm in ("minimax", "alpha_beta"):
            result, stats = solve_game(depth, distances, algorithm)
            print(f"{algorithm}: {json.dumps(result, ensure_ascii=False)}; "
                  f"访问节点 {stats.visited_nodes}, 评估状态 {stats.evaluated_states}, "
                  f"剪枝 {stats.cutoffs} 次")
        reverse_result, reverse_stats = solve_game(depth, distances, "alpha_beta", "right_to_left")
        print(f"alpha_beta 逆序对照: {json.dumps(reverse_result, ensure_ascii=False)}; "
              f"访问节点 {reverse_stats.visited_nodes}, 评估状态 {reverse_stats.evaluated_states}")
        gain_result, gain_stats = solve_game(depth, distances, "alpha_beta", "gain_first")
        print(f"alpha_beta 即时收益排序: {json.dumps(gain_result, ensure_ascii=False)}; "
              f"访问节点 {gain_stats.visited_nodes}, 评估状态 {gain_stats.evaluated_states}")


if __name__ == "__main__":
    distances = distance_matrix()
    if len(sys.argv) == 2 and sys.argv[1] == "--demo":
        run_demo(distances)
    elif len(sys.argv) == 2 and sys.argv[1] == "--matrix":
        print(format_matrix(distances))
    elif len(sys.argv) == 1:
        if sys.stdin.isatty():
            print("请输入搜索深度 H（如 H=2 或 H=4）：", end="", flush=True)
        try:
            depth = parse_depth(sys.stdin.readline())
            minimax_result, _ = solve_game(depth, distances, "minimax")
            result, _ = solve_game(depth, distances, "alpha_beta")
            if result != minimax_result:
                raise RuntimeError("Minimax 与 Alpha-Beta 结果不一致")
            print(json.dumps(result, ensure_ascii=False))
        except ValueError as exc:
            raise SystemExit(f"输入错误：{exc}") from exc
    else:
        raise SystemExit("用法：python3 problem4_treasures.py [--demo|--matrix]")
