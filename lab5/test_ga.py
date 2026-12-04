import os
import random
import subprocess
import sys
import unittest
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from ga import (ALL_CHROMOSOMES, EXPERIMENTS, L, OPTIMAL_CHROMOSOMES, OPTIMUM, Individual, Params, crossover,
                decode, evolution_rows, f, fitness, format_generation, format_log, roulette, run, series, spin,
                statistics_rows, to_x)

HERE = Path(__file__).parent


class Encoding(unittest.TestCase):
    def test_decode(self):
        self.assertEqual(decode("0000"), 0)
        self.assertEqual(decode("0101"), 5)
        self.assertEqual(decode("1111"), 15)

    def test_x_covers_unit_interval(self):
        self.assertEqual(to_x("0000"), 0)
        self.assertEqual(to_x("1111"), 1)
        self.assertAlmostEqual(to_x("0101"), 1 / 3)

    def test_sixteen_chromosomes(self):
        self.assertEqual(len(ALL_CHROMOSOMES), 2 ** L)
        self.assertEqual(len(set(ALL_CHROMOSOMES)), 16)


class Function(unittest.TestCase):
    def test_values(self):
        self.assertEqual(f(0), 0)
        self.assertEqual(f(1), 0)
        self.assertEqual(f(0.5), 1)
        self.assertAlmostEqual(f(0.25), 0.5)

    def test_optimum_of_four_bits(self):
        # x = 0.5 не кодируется четырьмя битами: ближайшие точки 7/15 и 8/15
        self.assertEqual(OPTIMAL_CHROMOSOMES, ["0111", "1000"])
        self.assertAlmostEqual(OPTIMUM, 14 / 15)
        self.assertAlmostEqual(fitness("0111"), fitness("1000"))


class Operators(unittest.TestCase):
    def test_crossover_swaps_tails(self):
        self.assertEqual(crossover("0101", "1100", 2), ("0100", "1101"))
        self.assertEqual(crossover("0000", "1111", 1), ("0111", "1000"))

    def test_roulette_proportional_to_fitness(self):
        population = [Individual(bits) for bits in ("0001", "1101", "1111", "0000")]
        probabilities, fallback = roulette(population)
        self.assertFalse(fallback)
        for actual, expected in zip(probabilities, [1 / 3, 2 / 3, 0, 0]):
            self.assertAlmostEqual(actual, expected)

    def test_roulette_with_zero_fitness_is_uniform(self):
        probabilities, fallback = roulette([Individual("0000"), Individual("1111")])
        self.assertTrue(fallback)
        self.assertEqual(probabilities, [0.5, 0.5])

    def test_spin_never_picks_zero_sector(self):
        rng = random.Random(0)
        picks = {spin([0.25, 0, 0.75, 0], rng)[0] for _ in range(1000)}
        self.assertEqual(picks, {0, 2})


class Run(unittest.TestCase):
    def test_reproducible_with_same_seed(self):
        params = Params(pc=0.8, pm=0.05, n=4, g=30, seed=3)
        self.assertEqual(format_log(run(params)), format_log(run(params)))

    def test_different_seed_differs(self):
        self.assertNotEqual(format_log(run(Params(seed=1))), format_log(run(Params(seed=2))))

    def test_sizes(self):
        for n in (2, 3, 5, 20):
            result = run(Params(n=n, g=31))
            self.assertEqual(len(result.generations), 31)
            self.assertTrue(all(len(g.population) == n for g in result.generations))

    def test_offspring_become_next_population(self):
        result = run(Params())
        for current, following in zip(result.generations, result.generations[1:]):
            self.assertEqual(current.offspring, [individual.bits for individual in following.population])

    def test_no_crossover_without_pc_and_no_mutation_without_pm(self):
        result = run(Params(pc=0, pm=0))
        for generation in result.generations[:-1]:
            self.assertTrue(all(not pair.crossed for pair in generation.pairs))
            self.assertEqual(generation.mutations, [])
            parents = {individual.bits for individual in generation.population}
            self.assertTrue(set(generation.offspring) <= parents)

    def test_pm_one_flips_every_bit(self):
        result = run(Params(pc=0, pm=1))
        first = result.generations[0]
        self.assertEqual(len(first.mutations), 4 * L)

    def test_crossover_point_in_range(self):
        result = run(Params(pc=1, n=20, g=50))
        points = {pair.point for g in result.generations for pair in g.pairs}
        self.assertEqual(points, {1, 2, 3})

    def test_best_is_maximum_over_run(self):
        result = run(Params())
        best, where = result.best
        self.assertEqual(best.fitness, max(g.max for g in result.generations))
        self.assertEqual(result.generations[where - 1].max, best.fitness)

    def test_statistics(self):
        generation = run(Params()).generations[0]
        values = generation.fitnesses
        self.assertEqual(generation.max, max(values))
        self.assertEqual(generation.min, min(values))
        self.assertAlmostEqual(generation.mean, sum(values) / len(values))

    def test_invalid_params(self):
        for params in (Params(pc=1.5), Params(pm=-0.1), Params(n=1), Params(n=21), Params(g=29)):
            with self.assertRaises(ValueError):
                run(params)

    def test_experiments_find_optimum_with_default_seed(self):
        for name, params in EXPERIMENTS.items():
            self.assertTrue(run(params).found_optimum, name)

    def test_series(self):
        stats = series(Params(pc=0.9, pm=0.15), runs=50)
        self.assertGreater(stats["found_share"], 0.9)


class Output(unittest.TestCase):
    def test_log_contains_required_parts(self):
        log = format_log(run(Params()))
        for text in ("Поколение: 1", "Хромосома:", "Десятичное значение:", "fitness:", "Родитель 1: особь №",
                     "Кроссовер выполнен: да", "Кроссовер выполнен: нет", "Точка кроссовера:",
                     "Мутация в особи №", "Максимальный fitness:", "Минимальный fitness:", "Средний fitness:"):
            self.assertIn(text, log)

    def test_last_generation_has_no_operators(self):
        result = run(Params())
        self.assertIn("эволюция завершена", format_generation(result.generations[-1], result.params))

    def test_tables(self):
        result = run(Params(n=5, g=30))
        self.assertEqual(len(evolution_rows(result)), 5 * 30)
        self.assertEqual(len(statistics_rows(result)), 30)

    def test_cli(self):
        output = subprocess.run([sys.executable, "ga.py", "--pc", "0.9", "--pm", "0.15"], cwd=HERE,
                                capture_output=True, text=True, check=True).stdout
        self.assertIn("x* =", output)
        self.assertIn("f(x*) =", output)

    def test_cli_rejects_bad_params(self):
        process = subprocess.run([sys.executable, "ga.py", "-g", "10"], cwd=HERE, capture_output=True, text=True)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("G должно быть не меньше 30", process.stderr)


if __name__ == "__main__":
    unittest.main()
