"""
Лабораторная работа №5, вариант 8.

Генетический алгоритм поиска максимума f(x) = 1 - |2x - 1| на [0, 1].

  кодирование - 4-битная хромосома b, x = b / (2^L - 1);
  селекция    - рулетка: вероятность стать родителем пропорциональна fitness;
  кроссовер   - одноточечный, с вероятностью pc;
  мутация     - побитовая, каждый бит инвертируется с вероятностью pm;
  замена      - потомки полностью заменяют родителей (без элитизма).
"""

import argparse
import random
from dataclasses import dataclass, field
from pathlib import Path

L = 4
MAX_CODE = 2 ** L - 1
FUNCTION_TEXT = "f(x) = 1 - |2x - 1|"


def f(x):
    return 1 - abs(2 * x - 1)


def decode(bits):
    return int(bits, 2)


def to_x(bits):
    return decode(bits) / MAX_CODE


def fitness(bits):
    return f(to_x(bits))


ALL_CHROMOSOMES = [format(code, f"0{L}b") for code in range(MAX_CODE + 1)]
OPTIMUM = max(fitness(bits) for bits in ALL_CHROMOSOMES)
OPTIMAL_CHROMOSOMES = [bits for bits in ALL_CHROMOSOMES if fitness(bits) == OPTIMUM]


@dataclass(frozen=True)
class Params:
    pc: float = 0.8
    pm: float = 0.05
    n: int = 4
    g: int = 30
    seed: int = 10

    def errors(self):
        problems = []
        if not 0 <= self.pc <= 1:
            problems.append("pc должна быть от 0 до 1")
        if not 0 <= self.pm <= 1:
            problems.append("pm должна быть от 0 до 1")
        if not 2 <= self.n <= 20:
            problems.append("N должно быть от 2 до 20")
        if self.g < 30:
            problems.append("G должно быть не меньше 30")
        return problems


@dataclass(frozen=True)
class Individual:
    bits: str

    @property
    def code(self):
        return decode(self.bits)

    @property
    def x(self):
        return to_x(self.bits)

    @property
    def fitness(self):
        return fitness(self.bits)


@dataclass
class Pair:
    parents: tuple[int, int]
    parent_draws: tuple[float, float]
    crossover_draw: float
    crossed: bool
    point: int | None
    children: tuple[str, ...]


@dataclass
class Mutation:
    child: int
    bit: int
    old: str
    new: str
    draw: float


@dataclass
class Generation:
    number: int
    population: list[Individual]
    probabilities: list[float]
    roulette_fallback: bool = False
    pairs: list[Pair] = field(default_factory=list)
    mutations: list[Mutation] = field(default_factory=list)
    offspring: list[str] = field(default_factory=list)

    @property
    def fitnesses(self):
        return [individual.fitness for individual in self.population]

    @property
    def max(self):
        return max(self.fitnesses)

    @property
    def min(self):
        return min(self.fitnesses)

    @property
    def mean(self):
        return sum(self.fitnesses) / len(self.population)

    @property
    def best(self):
        return max(self.population, key=lambda individual: individual.fitness)


@dataclass
class Result:
    params: Params
    generations: list[Generation]

    @property
    def best(self):
        """Лучшая особь за весь запуск и номер поколения, где она впервые появилась."""
        best, where = None, None
        for generation in self.generations:
            candidate = generation.best
            if best is None or candidate.fitness > best.fitness:
                best, where = candidate, generation.number
        return best, where

    @property
    def found_optimum(self):
        return self.best[0].fitness == OPTIMUM

    @property
    def optimum_generation(self):
        for generation in self.generations:
            if generation.max == OPTIMUM:
                return generation.number
        return None


def roulette(population):
    total = sum(individual.fitness for individual in population)
    if total == 0:
        # рулетка не определена при нулевой сумме: все сектора нулевые, выбираем равновероятно
        return [1 / len(population)] * len(population), True
    return [individual.fitness / total for individual in population], False


def spin(probabilities, rng):
    draw = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if draw < cumulative:
            return index, draw
    return len(probabilities) - 1, draw


def crossover(a, b, point):
    return a[:point] + b[point:], b[:point] + a[point:]


def flip(bit):
    return "1" if bit == "0" else "0"


def initial_population(n, rng):
    return [format(rng.randint(0, MAX_CODE), f"0{L}b") for _ in range(n)]


def breed(generation, params, rng):
    population = generation.population
    probabilities = generation.probabilities
    children = []
    while len(children) < params.n:
        first, first_draw = spin(probabilities, rng)
        second, second_draw = spin(probabilities, rng)
        crossover_draw = rng.random()
        crossed = crossover_draw < params.pc
        point = rng.randint(1, L - 1) if crossed else None
        a, b = population[first].bits, population[second].bits
        pair_children = crossover(a, b, point) if crossed else (a, b)
        # при нечётном N у последней пары берём только первого потомка
        pair_children = pair_children[:params.n - len(children)]
        generation.pairs.append(Pair((first, second), (first_draw, second_draw), crossover_draw,
                                     crossed, point, pair_children))
        children.extend(pair_children)

    mutated = []
    for child_index, bits in enumerate(children):
        new_bits = list(bits)
        for bit_index in range(L):
            draw = rng.random()
            if draw < params.pm:
                old = new_bits[bit_index]
                new_bits[bit_index] = flip(old)
                generation.mutations.append(Mutation(child_index, bit_index, old, new_bits[bit_index], draw))
        mutated.append("".join(new_bits))
    generation.offspring = mutated
    return mutated


def run(params):
    problems = params.errors()
    if problems:
        raise ValueError("; ".join(problems))
    rng = random.Random(params.seed)
    chromosomes = initial_population(params.n, rng)
    generations = []
    for number in range(1, params.g + 1):
        population = [Individual(bits) for bits in chromosomes]
        probabilities, fallback = roulette(population)
        generation = Generation(number, population, probabilities, fallback)
        generations.append(generation)
        if number < params.g:
            chromosomes = breed(generation, params, rng)
    return Result(params, generations)


def series(params, runs=200):
    """Статистика по многим запускам с seed = 1..runs: одиночный запуск слишком зависит от случая."""
    first_hits, holds, final_means = [], [], []
    for seed in range(1, runs + 1):
        result = run(Params(params.pc, params.pm, params.n, params.g, seed))
        hit = result.optimum_generation
        if hit is not None:
            first_hits.append(hit)
            after = result.generations[hit - 1:]
            holds.append(sum(generation.max == OPTIMUM for generation in after) / len(after))
        final_means.append(result.generations[-1].mean)
    return {
        "runs": runs,
        "found_share": len(first_hits) / runs,
        "mean_first_hit": sum(first_hits) / len(first_hits) if first_hits else None,
        "hold_share": sum(holds) / len(holds) if holds else None,
        "final_mean": sum(final_means) / runs,
    }


# ---------- текстовый лог ----------

def describe_individual(index, individual):
    return (f"{index}. Хромосома: {individual.bits} | Десятичное значение: {individual.code:2d} | "
            f"x: {individual.x:.4f} | fitness: {individual.fitness:.4f}")


def swapped(point):
    return f"обмен битом {L}" if point == L - 1 else f"обмен битами {point + 1}-{L}"


def format_generation(generation, params):
    lines = [f"Поколение: {generation.number}", "", "Популяция:"]
    lines += [describe_individual(i, individual) for i, individual in enumerate(generation.population, 1)]

    if generation.pairs:
        lines += ["", "Селекция (рулетка):"]
        if generation.roulette_fallback:
            lines.append("- Сумма fitness равна 0, рулетка не определена: все особи выбираются равновероятно")
        else:
            lines.append("- Вероятность выбора особи = fitness / сумма fitness, "
                         "поэтому более приспособленные чаще становятся родителями")
        shares = ", ".join(f"№{i}: {p:.3f}" for i, p in enumerate(generation.probabilities, 1))
        lines.append(f"- Доли рулетки: {shares}")

        child = 1
        for number, pair in enumerate(generation.pairs, 1):
            first, second = pair.parents
            lines += ["", f"Пара {number}:",
                      f"- Родитель 1: особь №{first + 1} ({generation.population[first].bits}), "
                      f"r = {pair.parent_draws[0]:.3f}",
                      f"- Родитель 2: особь №{second + 1} ({generation.population[second].bits}), "
                      f"r = {pair.parent_draws[1]:.3f}"]
            if first == second:
                lines.append("- Обе позиции рулетки попали на одну особь: она скрещивается сама с собой")
            lines.append("Кроссовер:")
            if pair.crossed:
                lines += [f"- Кроссовер выполнен: да (r = {pair.crossover_draw:.3f} < pc = {params.pc:g})",
                          f"- Точка кроссовера: {pair.point} ({swapped(pair.point)})"]
            else:
                lines += [f"- Кроссовер выполнен: нет (r = {pair.crossover_draw:.3f} ≥ pc = {params.pc:g}), "
                          "потомки - копии родителей"]
            if len(pair.children) == 1:
                lines.append("- N нечётное: из последней пары в новое поколение берётся только первый потомок")
            numbered = " и ".join(f"{bits} (потомок №{child + i})" for i, bits in enumerate(pair.children))
            lines.append(f"- Потомки: {numbered}")
            child += len(pair.children)

        lines += ["", f"Мутация (каждый бит инвертируется с вероятностью pm = {params.pm:g}):"]
        if generation.mutations:
            for mutation in generation.mutations:
                lines.append(f"- Мутация в особи №{mutation.child + 1}, бит {mutation.bit + 1} изменён "
                             f"с {mutation.old} на {mutation.new} (r = {mutation.draw:.3f} < pm)")
        else:
            lines.append("- Мутаций не было")
        lines.append(f"- Новое поколение: {' '.join(generation.offspring)}")
    else:
        lines += ["", "Последнее поколение: операторы не применяются, эволюция завершена."]

    lines += ["", "Статистика поколения:",
              f"- Максимальный fitness: {generation.max:.4f}",
              f"- Минимальный fitness: {generation.min:.4f}",
              f"- Средний fitness: {generation.mean:.4f}"]
    return "\n".join(lines)


def format_log(result):
    return "\n\n".join(format_generation(generation, result.params) for generation in result.generations)


def format_summary(result):
    best, where = result.best
    params = result.params
    status = "найден глобальный максимум" if result.found_optimum else "глобальный максимум не найден"
    return "\n".join([
        f"Параметры: N = {params.n}, L = {L}, pc = {params.pc:g}, pm = {params.pm:g}, "
        f"G = {params.g}, seed = {params.seed}",
        f"Лучшая хромосома: {best.bits} (десятичное {best.code}), впервые в поколении {where}",
        f"x* = {best.x:.4f}",
        f"f(x*) = {best.fitness:.4f} ({status}; максимум при L = 4: {OPTIMUM:.4f} "
        f"у хромосом {' и '.join(OPTIMAL_CHROMOSOMES)})",
    ])


# ---------- таблицы ----------

def evolution_rows(result):
    return [{"Поколение": generation.number, "Номер особи": index, "Хромосома": individual.bits,
             "Десятичное значение": individual.code, "x": round(individual.x, 4),
             "f(x)": round(individual.fitness, 4)}
            for generation in result.generations
            for index, individual in enumerate(generation.population, 1)]


def statistics_rows(result):
    return [{"Поколение": generation.number, "Минимальный fitness": round(generation.min, 4),
             "Средний fitness": round(generation.mean, 4), "Максимальный fitness": round(generation.max, 4),
             "Лучшая хромосома": generation.best.bits}
            for generation in result.generations]


def markdown_table(rows):
    header = list(rows[0])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(f"{row[key]:.4f}" if isinstance(row[key], float) else str(row[key])
                                for key in header) + " |" for row in rows]
    return "\n".join(lines)


# ---------- эксперименты ----------

EXPERIMENTS = {
    "Эксперимент 1": Params(pc=0.8, pm=0.05, n=4, g=30),
    "Эксперимент 2": Params(pc=0.4, pm=0.01, n=4, g=30),
    "Эксперимент 3": Params(pc=0.9, pm=0.15, n=4, g=30),
    "Эксперимент 4": Params(pc=0.8, pm=0.05, n=12, g=30),
}


# ---------- графики ----------

def plot_function(result=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.2))
    xs = [i / 400 for i in range(401)]
    ax.plot(xs, [f(x) for x in xs], color="tab:gray", lw=1, label=FUNCTION_TEXT)
    ax.scatter([to_x(b) for b in ALL_CHROMOSOMES], [fitness(b) for b in ALL_CHROMOSOMES],
               color="tab:blue", zorder=3, label="16 значений 4-битной хромосомы")
    for bits in ALL_CHROMOSOMES:
        ax.annotate(bits, (to_x(bits), fitness(bits)), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=6, rotation=90)
    if result:
        best, _ = result.best
        ax.scatter([best.x], [best.fitness], s=140, facecolors="none", edgecolors="tab:red", lw=2,
                   zorder=4, label=f"найдено: {best.bits}")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_ylim(-0.05, 1.25)
    ax.legend(loc="lower center", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_fitness(result, title=None):
    import matplotlib.pyplot as plt

    numbers = [generation.number for generation in result.generations]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(numbers, [g.max for g in result.generations], marker="o", ms=3, label="максимальный")
    ax.plot(numbers, [g.mean for g in result.generations], label="средний")
    ax.plot(numbers, [g.min for g in result.generations], ls=":", label="минимальный")
    ax.axhline(OPTIMUM, color="black", ls="--", lw=1, label=f"глобальный максимум {OPTIMUM:.4f}")
    ax.set_xlabel("поколение")
    ax.set_ylabel("fitness")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title or "Изменение fitness по поколениям")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_comparison(results):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name, result in results.items():
        params = result.params
        ax.plot([g.number for g in result.generations], [g.max for g in result.generations], marker="o", ms=3,
                label=f"{name}: N={params.n}, pc={params.pc:g}, pm={params.pm:g}")
    ax.axhline(OPTIMUM, color="black", ls="--", lw=1, label="глобальный максимум")
    ax.set_xlabel("поколение")
    ax.set_ylabel("максимальный fitness")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def save_figures(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(folder)
    figures = {"function.png": plot_function()}
    results = {name: run(params) for name, params in EXPERIMENTS.items()}
    for number, (name, result) in enumerate(results.items(), 1):
        figures[f"experiment{number}.png"] = plot_fitness(result, f"{name}: {short(result.params)}")
    figures["comparison.png"] = plot_comparison(results)
    for name, fig in figures.items():
        fig.savefig(folder / name, dpi=130)
        plt.close(fig)
        print(f"сохранено {folder / name}")


def short(params):
    return f"N = {params.n}, pc = {params.pc:g}, pm = {params.pm:g}, G = {params.g}, seed = {params.seed}"


def print_experiments(runs):
    for name, params in EXPERIMENTS.items():
        result = run(params)
        stats = series(params, runs)
        print(f"== {name} ==")
        print(format_summary(result))
        hit = result.optimum_generation
        print(f"Максимум впервые в поколении: {hit if hit else '-'}; "
              f"средний fitness последнего поколения: {result.generations[-1].mean:.4f}")
        mean_hit = f"{stats['mean_first_hit']:.1f}" if stats["mean_first_hit"] else "-"
        print(f"Серия из {runs} запусков: максимум найден в {stats['found_share']:.0%}, "
              f"в среднем к поколению {mean_hit}; "
              f"после находки максимум удерживается в {stats['hold_share']:.0%} поколений, "
              f"средний fitness последнего поколения {stats['final_mean']:.4f}")
        print()


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"Генетический алгоритм: максимум {FUNCTION_TEXT} на [0, 1]")
    parser.add_argument("--pc", type=float, default=0.8, help="вероятность кроссовера")
    parser.add_argument("--pm", type=float, default=0.05, help="вероятность мутации")
    parser.add_argument("-n", type=int, default=4, help="размер популяции, 2..20")
    parser.add_argument("-g", type=int, default=30, help="число поколений, не меньше 30")
    parser.add_argument("--seed", type=int, default=10, help="зерно генератора случайных чисел")
    parser.add_argument("--tables", action="store_true", help="вывести таблицы в формате Markdown")
    parser.add_argument("--experiments", action="store_true", help="сводка по всем экспериментам")
    parser.add_argument("--runs", type=int, default=200, help="число запусков в серии для --experiments")
    parser.add_argument("--save-figures", action="store_true", help="сохранить графики для отчёта")
    args = parser.parse_args(argv)

    if args.save_figures:
        save_figures(Path(__file__).parent)
        return
    if args.experiments:
        print_experiments(args.runs)
        return

    params = Params(args.pc, args.pm, args.n, args.g, args.seed)
    problems = params.errors()
    if problems:
        parser.error("; ".join(problems))
    result = run(params)
    if args.tables:
        print(markdown_table(statistics_rows(result)))
        print()
        print(markdown_table(evolution_rows(result)))
    else:
        print(format_log(result))
        print()
    print(format_summary(result))


if __name__ == "__main__":
    main()
