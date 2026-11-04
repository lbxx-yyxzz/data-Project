"""实验二·题目三：从标准输入读取 JSON 博弈树，输出 MAX 的最佳得分。

输入可以是树本身，或题目样例使用的 {"tree_structure": 树}。
非叶节点的 children 按给定顺序从左到右访问；根节点为 MAX。
运行 `python3 problem3_alpha_beta.py --demo` 可查看样例和剪枝统计。
"""

import json
import sys
from dataclasses import dataclass
from math import inf
from typing import List, Optional, TextIO, Tuple, Union


Score = Union[int, float]


class TreeNode:
    def __init__(self, value: Optional[Score] = None, children: Optional[List["TreeNode"]] = None):
        self.value = value
        self.children = children if children is not None else []


@dataclass
class SearchStats:
    visited_nodes: int = 0
    evaluated_leaves: int = 0
    cutoffs: int = 0
    pruned_children: int = 0


def build_tree(data: dict, is_maximizing_player: bool = True) -> TreeNode:
    """把题目中的 JSON 结构转为 TreeNode，并检查玩家层次。"""
    if not isinstance(data, dict):
        raise ValueError("每个节点必须是 JSON 对象")
    if "is_maximizing_player" in data and data["is_maximizing_player"] is not is_maximizing_player:
        raise ValueError("节点的 is_maximizing_player 与交替回合不符")

    if "value" in data:
        value = data["value"]
        if type(value) not in (int, float) or data.get("children"):
            raise ValueError("叶子节点必须只有数值 value，不能有子节点")
        return TreeNode(value=value)

    children = data.get("children")
    if not isinstance(children, list) or not children:
        raise ValueError("非叶节点必须有非空 children 列表")
    return TreeNode(children=[build_tree(child, not is_maximizing_player) for child in children])


def alpha_beta_with_stats(
    root: TreeNode, order: str = "left_to_right"
) -> Tuple[Score, SearchStats]:
    """Alpha-Beta 搜索；默认严格从左到右访问子节点。"""
    if order not in ("left_to_right", "right_to_left"):
        raise ValueError("order 必须是 left_to_right 或 right_to_left")
    stats = SearchStats()

    def search(node: TreeNode, maximizing: bool, alpha: float, beta: float) -> Score:
        stats.visited_nodes += 1
        if not node.children:
            if node.value is None:
                raise ValueError("叶子节点缺少 value")
            stats.evaluated_leaves += 1
            return node.value

        children = node.children if order == "left_to_right" else list(reversed(node.children))
        best: Score = -inf if maximizing else inf
        for index, child in enumerate(children):
            value = search(child, not maximizing, alpha, beta)
            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if alpha >= beta:
                remaining = len(children) - index - 1
                if remaining:
                    stats.cutoffs += 1
                    stats.pruned_children += remaining
                break
        return best

    return search(root, True, -inf, inf), stats


def alpha_beta(root: TreeNode) -> Score:
    """按题目要求，仅返回根节点 MAX 玩家的最佳得分。"""
    return alpha_beta_with_stats(root)[0]


def minimax_with_stats(root: TreeNode) -> Tuple[Score, SearchStats]:
    """不剪枝的对照算法，供实验报告比较访问开销。"""
    stats = SearchStats()

    def search(node: TreeNode, maximizing: bool) -> Score:
        stats.visited_nodes += 1
        if not node.children:
            if node.value is None:
                raise ValueError("叶子节点缺少 value")
            stats.evaluated_leaves += 1
            return node.value
        child_values = [search(child, not maximizing) for child in node.children]
        return max(child_values) if maximizing else min(child_values)

    return search(root, True), stats


def read_tree_input(stream: TextIO) -> TreeNode:
    """逐行读取完整 JSON；交互输入在最后一个 } 后即可结束。"""
    if stream.isatty():
        print("请输入 JSON 格式博弈树（最后一个 } 后结束）：")
    lines = []
    while True:
        line = stream.readline()
        if not line:
            raise ValueError("JSON 输入不完整")
        lines.append(line)
        try:
            data = json.loads("".join(lines))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "tree_structure" in data:
            data = data["tree_structure"]
        return build_tree(data)


def run_demo() -> None:
    """题目给定的树：左 MIN=[MAX(3,5), MAX(6,9)]，右 MIN=[MAX(6,9), MAX(1,2)]。"""
    def max_node(a: int, b: int) -> TreeNode:
        return TreeNode(children=[TreeNode(value=a), TreeNode(value=b)])

    root = TreeNode(children=[
        TreeNode(children=[max_node(3, 5), max_node(6, 9)]),
        TreeNode(children=[max_node(6, 9), max_node(1, 2)]),
    ])
    value, stats = alpha_beta_with_stats(root)
    minimax_value, minimax_stats = minimax_with_stats(root)
    reverse_value, reverse_stats = alpha_beta_with_stats(root, "right_to_left")
    print("最佳得分:", value)
    print("Minimax: 得分", minimax_value, "评估叶子", minimax_stats.evaluated_leaves)
    print("Alpha-Beta 左到右: 得分", value, "评估叶子", stats.evaluated_leaves,
          "剪枝次数", stats.cutoffs)
    print("Alpha-Beta 右到左: 得分", reverse_value, "评估叶子", reverse_stats.evaluated_leaves,
          "剪枝次数", reverse_stats.cutoffs)

    # 额外场景：同一棵树只改变访问顺序，观察剪枝开销差异。
    order_example = TreeNode(children=[
        TreeNode(children=[TreeNode(value=8), TreeNode(value=9)]),
        TreeNode(children=[TreeNode(value=1), TreeNode(value=2)]),
    ])
    left_stats = alpha_beta_with_stats(order_example)[1]
    right_stats = alpha_beta_with_stats(order_example, "right_to_left")[1]
    print("额外访问顺序对照: 左到右评估叶子", left_stats.evaluated_leaves,
          "右到左评估叶子", right_stats.evaluated_leaves)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--demo":
        run_demo()
    elif len(sys.argv) == 1:
        try:
            root = read_tree_input(sys.stdin)
            print(alpha_beta(root))
        except ValueError as exc:
            raise SystemExit(f"输入错误：{exc}") from exc
    else:
        raise SystemExit("用法：python3 problem3_alpha_beta.py [--demo]")
