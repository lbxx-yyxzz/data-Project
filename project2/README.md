# 实验二：搜索算法

本目录包含四道题的 Python 3 程序；只使用标准库。请在本目录打开终端运行，或使用脚本的绝对路径。输入中的坐标均为 `(行, 列)`，从 0 开始计数。

| 文件 | 内容 | 直接运行时的输入与输出 |
| --- | --- | --- |
| `problem1_maze.py` | A* 迷宫最短路 | 输入起点、终点和二维地图；输出路径坐标列表，无解输出 `[]` |
| `problem2_weighted.py` | A* 加权地形 | 输入起点、终点和二维地图；输出最小总代价，无解输出 `-1` |
| `problem3_alpha_beta.py` | Minimax 与 Alpha-Beta | 输入 JSON 格式博弈树；输出根节点 MAX 的最佳得分 |
| `problem4_treasures.py` | 四宝藏竞争 | 输入 `H=2` 或 `H=4`；输出 A 的最优首步及收益差 |

## 复现报告数据

四个程序均可运行 `--demo`；题四还支持 `--matrix`，单独输出距离矩阵。

```bash
python3 problem1_maze.py --demo
python3 problem2_weighted.py --demo
python3 problem3_alpha_beta.py --demo
python3 problem4_treasures.py --demo
python3 problem4_treasures.py --matrix
python3 benchmark.py
```

`benchmark.py` 在讲义样例上对题一、题二启发函数以及题四深度 4 的搜索策略计时：每组调用 1000 次，重复 7 组，报告单次耗时中位数。题四的距离矩阵先计算，不计入博弈搜索耗时。运行时间会随机器与系统负载变化，报告中的节点数则按固定访问顺序复现。

报告的特殊输入验证可运行：

```bash
python3 - <<'PY'
from problem1_maze import a_star_with_stats
from problem2_weighted import a_star_weighted_with_stats
blocked = [['S', 'X', 'E']]
zero_cost = [['S', 0, 0, 'E']]
for heuristic in ('zero', 'manhattan'):
    print('题一', heuristic, a_star_with_stats((0, 0), (0, 2), blocked, heuristic))
for heuristic in ('zero', 'safe_manhattan'):
    print('题二', heuristic, a_star_weighted_with_stats((0, 0), (0, 3), zero_cost, heuristic))
PY
```

题一报告中的自设 10×10 无障碍网格可按下列命令复现；输出应为最短代价 18，`h=0` 扩展 100 个节点，曼哈顿启发扩展 19 个节点。

```bash
python3 - <<'PY'
from problem1_maze import a_star_with_stats
grid = [['.'] * 10 for _ in range(10)]
for heuristic in ('zero', 'manhattan'):
    path, expanded = a_star_with_stats((0, 0), (9, 9), grid, heuristic)
    print(heuristic, '最短代价', len(path) - 1, '扩展节点', expanded)
PY
```

## 自行输入

题一和题二依次输入两行坐标，再输入 Python 二维列表地图。题一地图使用 `S`、`E`、`.`、`X`，其中 `X` 不可通行；题二使用 `S`、`E`、`X` 和非负整数地形代价，进入 `E` 的代价为 0。地图可以分多行输入，完整列表结束后程序自动计算。

题一示例：

```text
(0, 0)
(0, 2)
[['S', '.', 'E']]
```

题二示例：

```text
(0, 0)
(0, 2)
[['S', 3, 'E']]
```

题三输入 JSON 对象；内部节点有 `children` 数组，叶节点有数值 `value`，根节点为 MAX，后续层次交替。可以传入树本身，也可以用 `tree_structure` 包裹。例如：

```json
{"children": [{"value": 3}, {"value": 5}]}
```

题四直接运行后输入一行 `H=2` 或 `H=4`。本题地图、宝藏价值与双方初始位置已在程序中按实验讲义给定；`--demo` 展示 Minimax、Alpha-Beta、逆序与即时收益排序的访问节点和评估状态数。

节点统计取决于同分时的入堆次序和子节点访问顺序，程序已固定这些规则。
