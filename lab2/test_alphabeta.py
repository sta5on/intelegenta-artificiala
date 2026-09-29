import random
import subprocess
import sys
import unittest
from pathlib import Path

from alphabeta import Stats, alphabeta, generate_tree, leaf_marks, min_leaves, minimax

SMALL = [[3, 5], [2, 9]]
# Рассел и Норвиг, «Искусственный интеллект: современный подход», рис. 5.5
TEXTBOOK = [[3, 12, 8], [2, 4, 6], [14, 5, 2]]


def leaves_of(node):
    if isinstance(node, int):
        return [node]
    return [leaf for child in node for leaf in leaves_of(child)]


def depth_of(node):
    if isinstance(node, int):
        return 0
    return 1 + depth_of(node[0])


def build(values, width):
    """Собирает дерево из плоского списка листьев."""
    level = list(values)
    while len(level) > 1:
        level = [level[i:i + width] for i in range(0, len(level), width)]
    return level[0]


def best_first(node, maximizing=True):
    """Переставляет детей так, чтобы лучший для ходящего игрока ход шёл первым."""
    if isinstance(node, int):
        return node
    children = [best_first(child, not maximizing) for child in node]
    return sorted(children, key=lambda child: minimax(child, Stats(), not maximizing), reverse=maximizing)


class Minimax(unittest.TestCase):
    def test_small_tree(self):
        self.assertEqual(minimax(SMALL, Stats()), 3)

    def test_textbook_tree(self):
        self.assertEqual(minimax(TEXTBOOK, Stats()), 3)

    def test_single_leaf(self):
        stats = Stats()
        self.assertEqual(minimax(7, stats), 7)
        self.assertEqual(stats.nodes, 1)

    def test_min_at_root(self):
        self.assertEqual(minimax(SMALL, Stats(), maximizing=False), 5)

    def test_visits_every_node(self):
        stats = Stats()
        minimax(generate_tree(6, 2, random.Random(0)), stats)
        self.assertEqual(stats.nodes, 127)
        self.assertEqual(stats.leaves, 64)
        self.assertEqual(stats.cutoffs, [])


class AlphaBeta(unittest.TestCase):
    def test_small_tree_skips_last_leaf(self):
        stats = Stats()
        self.assertEqual(alphabeta(SMALL, stats), 3)
        self.assertEqual(stats.leaves, 3)
        self.assertEqual(len(stats.cutoffs), 1)
        self.assertEqual(leaf_marks(SMALL, stats.cutoffs), [(3, True), (5, True), (2, True), (9, False)])

    def test_textbook_tree_skips_4_and_6(self):
        stats = Stats()
        self.assertEqual(alphabeta(TEXTBOOK, stats), 3)
        self.assertEqual(stats.leaves, 7)
        skipped = [value for value, checked in leaf_marks(TEXTBOOK, stats.cutoffs) if not checked]
        self.assertEqual(skipped, [4, 6])

    def test_no_cutoff_when_order_is_bad(self):
        stats = Stats()
        self.assertEqual(alphabeta([[1, 2], [3, 4]], stats), 3)
        self.assertEqual(stats.leaves, 4)
        self.assertEqual(stats.cutoffs, [])

    def test_min_at_root(self):
        self.assertEqual(alphabeta(SMALL, Stats(), maximizing=False), 5)

    def test_agrees_with_minimax_on_random_trees(self):
        for depth, width in [(6, 2), (5, 3), (3, 4), (1, 5)]:
            for seed in range(300):
                tree = generate_tree(depth, width, random.Random(seed))
                mm, ab = Stats(), Stats()
                self.assertEqual(alphabeta(tree, ab), minimax(tree, mm), (depth, width, seed))
                self.assertLessEqual(ab.nodes, mm.nodes)

    def test_negative_leaves(self):
        tree = generate_tree(6, 2, random.Random(5), low=-100, high=100)
        self.assertEqual(alphabeta(tree, Stats()), minimax(tree, Stats()))

    def test_perfect_order_reaches_theoretical_minimum(self):
        for depth, width in [(6, 2), (4, 3), (5, 2)]:
            values = random.Random(1).sample(range(10_000), width ** depth)
            tree = best_first(build(values, width))
            stats = Stats()
            alphabeta(tree, stats)
            self.assertEqual(stats.leaves, min_leaves(depth, width), (depth, width))

    def test_leaf_marks_count_matches_stats(self):
        tree = generate_tree(6, 2, random.Random(42))
        stats = Stats()
        alphabeta(tree, stats)
        checked = sum(1 for _, was_checked in leaf_marks(tree, stats.cutoffs) if was_checked)
        self.assertEqual(checked, stats.leaves)


class Tree(unittest.TestCase):
    def test_shape(self):
        tree = generate_tree(6, 2, random.Random(0))
        self.assertEqual(depth_of(tree), 6)
        self.assertEqual(len(leaves_of(tree)), 64)

    def test_same_seed_same_tree(self):
        self.assertEqual(generate_tree(6, 2, random.Random(7)), generate_tree(6, 2, random.Random(7)))

    def test_values_in_range(self):
        leaves = leaves_of(generate_tree(6, 2, random.Random(0), low=-3, high=3))
        self.assertTrue(all(-3 <= leaf <= 3 for leaf in leaves))


class CommandLine(unittest.TestCase):
    def test_runs_from_terminal(self):
        script = Path(__file__).with_name("alphabeta.py")
        result = subprocess.run(
            [sys.executable, str(script), "--trials", "20", "--repeats", "10"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("Альфа-бета", result.stdout)
        self.assertIn("значение в корне совпало: 20 из 20", result.stdout)


if __name__ == "__main__":
    unittest.main()
