"""
Лабораторная работа №2, вариант 3.

Мини-макс и мини-макс с альфа-бета отсечением на дереве игры
глубиной 6 и шириной 2. Листья заполняются генератором случайных чисел.

Дерево хранится вложенными списками: лист - целое число (оценка позиции
для MAX), внутренний узел - список детей. В корне ходит MAX, дальше
уровни чередуются: MIN, MAX, MIN, ...
"""

import argparse
import math
import random
import time
from dataclasses import dataclass, field

DEPTH = 6
WIDTH = 2
LOW, HIGH = 0, 99


@dataclass
class Stats:
    nodes: int = 0
    leaves: int = 0
    # (узел, индекс первого пропущенного ребёнка) для каждого отсечения
    cutoffs: list = field(default_factory=list)


def generate_tree(depth, width, rng, low=LOW, high=HIGH):
    if depth == 0:
        return rng.randint(low, high)
    return [generate_tree(depth - 1, width, rng, low, high) for _ in range(width)]


def minimax(node, stats, maximizing=True):
    stats.nodes += 1
    if isinstance(node, int):
        stats.leaves += 1
        return node

    best = -math.inf if maximizing else math.inf
    for child in node:
        value = minimax(child, stats, not maximizing)
        if maximizing:
            best = max(best, value)
        else:
            best = min(best, value)
    return best


def alphabeta(node, stats, maximizing=True, alpha=-math.inf, beta=math.inf):
    """
    alpha - лучшее, что MAX уже гарантировал себе на пути от корня,
    beta  - лучшее, что гарантировал себе MIN.
    Если alpha >= beta, игрок выше по дереву в этот узел не пойдёт,
    поэтому остальных детей можно не смотреть.
    """
    stats.nodes += 1
    if isinstance(node, int):
        stats.leaves += 1
        return node

    best = -math.inf if maximizing else math.inf
    for i, child in enumerate(node):
        value = alphabeta(child, stats, not maximizing, alpha, beta)
        if maximizing:
            best = max(best, value)
            alpha = max(alpha, best)
        else:
            best = min(best, value)
            beta = min(beta, best)
        if alpha >= beta:
            if i + 1 < len(node):
                stats.cutoffs.append((node, i + 1))
            break
    return best


def min_leaves(depth, width):
    """Сколько листьев проверит альфа-бета при идеальном порядке ходов (Кнут и Мур, 1975)."""
    return width ** math.ceil(depth / 2) + width ** (depth // 2) - 1


def leaf_marks(tree, cutoffs):
    """Листья слева направо в виде пар (значение, проверил ли его альфа-бета)."""
    # список не может быть ключом словаря, поэтому узлы узнаём по id
    cut_from = {id(node): start for node, start in cutoffs}
    marks = []

    def walk(node, checked):
        if isinstance(node, int):
            marks.append((node, checked))
            return
        start = cut_from.get(id(node), len(node))
        for i, child in enumerate(node):
            walk(child, checked and i < start)

    walk(tree, True)
    return marks


def render_leaves(marks, width):
    """Строка на каждое поддерево третьего снизу уровня; соседние листья-братья стоят рядом."""
    cell = max(len(str(value)) for value, _ in marks)
    per_line = width ** 3
    lines = []
    for start in range(0, len(marks), per_line):
        parts = []
        for i, (value, checked) in enumerate(marks[start:start + per_line]):
            if i and i % (width * width) == 0:
                parts.append("|")
            elif i and i % width == 0:
                parts.append(" ")
            parts.append(str(value).rjust(cell) if checked else "-" * cell)
        lines.append(" ".join(parts))
    return "\n".join(lines)


def average_time(algorithm, tree, repeats):
    start = time.perf_counter()
    for _ in range(repeats):
        algorithm(tree, Stats())
    return (time.perf_counter() - start) / repeats


def print_single_tree(tree, args):
    mm, ab = Stats(), Stats()
    mm_value = minimax(tree, mm)
    ab_value = alphabeta(tree, ab)
    mm_time = average_time(minimax, tree, args.repeats) * 1e6
    ab_time = average_time(alphabeta, tree, args.repeats) * 1e6

    print(f"Дерево: глубина {args.depth}, ширина {args.width}, "
          f"листья - случайные целые от {LOW} до {HIGH}, seed={args.seed}")
    print()
    if mm.leaves <= 512:
        print("Листья слева направо, '--' - лист, который альфа-бета не проверял:")
        print(render_leaves(leaf_marks(tree, ab.cutoffs), args.width))
        print()

    print(f"{'':28}{'Мини-макс':>12}{'Альфа-бета':>12}")
    print(f"{'Значение в корне':28}{mm_value:>12}{ab_value:>12}")
    print(f"{'Проверено узлов':28}{mm.nodes:>12}{ab.nodes:>12}")
    print(f"{'  из них листьев':28}{mm.leaves:>12}{ab.leaves:>12}")
    print(f"{'Отсечений':28}{len(mm.cutoffs):>12}{len(ab.cutoffs):>12}")
    print(f"{'Время на запуск, мкс':28}{mm_time:>12.1f}{ab_time:>12.1f}")
    print(f"(время - среднее по {args.repeats} запускам)")


def print_many_trees(args, repeats=10):
    ab_nodes, ab_leaves = [], []
    mm_time = ab_time = 0.0
    same_value = 0
    for seed in range(args.trials):
        tree = generate_tree(args.depth, args.width, random.Random(seed))
        mm, ab = Stats(), Stats()
        if minimax(tree, mm) == alphabeta(tree, ab):
            same_value += 1
        ab_nodes.append(ab.nodes)
        ab_leaves.append(ab.leaves)
        mm_time += average_time(minimax, tree, repeats)
        ab_time += average_time(alphabeta, tree, repeats)

    saved = 1 - sum(ab_nodes) / (mm.nodes * args.trials)
    print(f"Случайных деревьев: {args.trials} (seed от 0 до {args.trials - 1})")
    print(f"  мини-макс, узлов: всегда {mm.nodes}, из них листьев {mm.leaves}")
    print(f"  альфа-бета, узлов: в среднем {sum(ab_nodes) / args.trials:.1f}, "
          f"минимум {min(ab_nodes)}, максимум {max(ab_nodes)}")
    print(f"  альфа-бета, листьев: в среднем {sum(ab_leaves) / args.trials:.1f}, "
          f"минимум {min(ab_leaves)}, максимум {max(ab_leaves)}")
    print(f"  альфа-бета проверяет в среднем на {saved:.0%} узлов меньше")
    print(f"  среднее время на дерево, мкс: мини-макс {mm_time / args.trials * 1e6:.1f}, "
          f"альфа-бета {ab_time / args.trials * 1e6:.1f}")
    print(f"  минимум листьев при идеальном порядке ходов: "
          f"{min_leaves(args.depth, args.width)} из {mm.leaves}")
    print(f"  значение в корне совпало: {same_value} из {args.trials}")


def main():
    parser = argparse.ArgumentParser(description="Мини-макс против мини-макса с альфа-бета отсечением")
    parser.add_argument("--seed", type=int, default=42, help="зерно генератора для основного дерева")
    parser.add_argument("--depth", type=int, default=DEPTH)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--trials", type=int, default=1000, help="сколько случайных деревьев прогнать для статистики")
    parser.add_argument("--repeats", type=int, default=2000, help="сколько раз запускать алгоритм при замере времени")
    args = parser.parse_args()

    tree = generate_tree(args.depth, args.width, random.Random(args.seed))
    print_single_tree(tree, args)
    print()
    print_many_trees(args)


if __name__ == "__main__":
    main()
