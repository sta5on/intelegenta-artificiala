"""
Лабораторная работа №4, вариант 1.

Нечёткая система Мамдани: вероятность осадков по температуре,
влажности и атмосферному давлению.

  фаззификация   - степени принадлежности входов термам (трапеции);
  правила        - И = min, ИЛИ = max, сила правила срезает его выходной терм;
  агрегация      - max по всем срезанным термам;
  дефаззификация - центр тяжести (центроид) агрегированного множества.
"""

import argparse
import math
from dataclasses import dataclass

import numpy as np


def trapezoid(x, a, b, c, d):
    """
    Трапеция: 0 до a, рост до 1 на [a, b], 1 на [b, c], спад до 0 на [c, d].
    Треугольник - частный случай b == c. При a == b или c == d склон
    вертикальный: так задаются крайние термы, прижатые к границе диапазона.
    """
    x = np.asarray(x, dtype=float)
    rise = np.where(x >= b, 1.0, 0.0) if a == b else np.clip((x - a) / (b - a), 0, 1)
    fall = np.where(x <= c, 1.0, 0.0) if c == d else np.clip((d - x) / (d - c), 0, 1)
    return np.minimum(rise, fall)


@dataclass
class Variable:
    name: str
    title: str
    unit: str
    low: float
    high: float
    terms: dict  # ключ терма -> (подпись, (a, b, c, d))

    def fuzzify(self, value):
        return {term: float(trapezoid(value, *points)) for term, (_, points) in self.terms.items()}

    def label(self, term):
        return self.terms[term][0]

    def universe(self, points=1001):
        return np.linspace(self.low, self.high, points)


TEMPERATURE = Variable("temperature", "Температура", "°C", -20, 40, {
    "low": ("низкая", (-20, -20, 0, 10)),
    "moderate": ("умеренная", (0, 10, 18, 28)),
    "high": ("высокая", (18, 28, 40, 40)),
})
HUMIDITY = Variable("humidity", "Влажность", "%", 0, 100, {
    "low": ("низкая", (0, 0, 30, 50)),
    "medium": ("средняя", (30, 50, 60, 80)),
    "high": ("высокая", (60, 80, 100, 100)),
})
PRESSURE = Variable("pressure", "Давление", "гПа", 970, 1050, {
    "low": ("низкое", (970, 970, 995, 1008)),
    "medium": ("среднее", (995, 1008, 1018, 1030)),
    "high": ("высокое", (1018, 1030, 1050, 1050)),
})
PRECIPITATION = Variable("precipitation", "Вероятность осадков", "%", 0, 100, {
    "low": ("низкая", (0, 0, 20, 40)),
    "medium": ("средняя", (20, 50, 50, 80)),
    "high": ("высокая", (60, 80, 100, 100)),
})

INPUTS = [TEMPERATURE, HUMIDITY, PRESSURE]
VARIABLES = {v.name: v for v in INPUTS}


class Is:
    def __init__(self, variable, term):
        self.variable, self.term = variable, term

    def strength(self, memberships):
        return memberships[self.variable.name][self.term]

    def text(self):
        return f"{self.variable.title.lower()} {self.variable.label(self.term)}"


class And:
    def __init__(self, *parts):
        self.parts = parts

    def strength(self, memberships):
        return min(part.strength(memberships) for part in self.parts)

    def text(self):
        return " И ".join(_wrap(part) for part in self.parts)


class Or:
    def __init__(self, *parts):
        self.parts = parts

    def strength(self, memberships):
        return max(part.strength(memberships) for part in self.parts)

    def text(self):
        return " ИЛИ ".join(_wrap(part) for part in self.parts)


def _wrap(part):
    return f"({part.text()})" if isinstance(part, (And, Or)) else part.text()


@dataclass
class Rule:
    condition: object
    output: str
    source: str  # "задание" или "добавлено"

    def text(self):
        return f"ЕСЛИ {self.condition.text()}, ТО вероятность осадков {PRECIPITATION.label(self.output)}"


T, H, P = TEMPERATURE, HUMIDITY, PRESSURE

RULES = [
    Rule(And(Is(T, "low"), Is(H, "high")), "high", "задание"),
    Rule(And(Is(T, "moderate"), Is(H, "high")), "high", "задание"),
    Rule(And(Is(T, "high"), Is(P, "high")), "low", "задание"),
    Rule(And(Is(T, "high"), Is(H, "low")), "low", "задание"),
    Rule(And(Is(P, "low"), Is(H, "high")), "high", "задание"),
    Rule(And(Is(P, "medium"), Is(H, "medium")), "medium", "задание"),
    Rule(And(Is(T, "low"), Is(P, "low")), "high", "задание"),
    Rule(And(Is(T, "moderate"), Is(P, "high")), "low", "задание"),
    Rule(And(Is(T, "high"), Is(H, "medium")), "medium", "задание"),
    # Без правил ниже часть сочетаний термов не покрыта ни одним правилом,
    # и выходное множество получается пустым (см. test_every_term_combination_fires_a_rule)
    # ИЛИ здесь только между разными переменными: «низкая ИЛИ средняя» по одной переменной
    # на стыке термов даёт max(0.5, 0.5) = 0.5 и провал вероятности посреди диапазона
    Rule(Or(Is(H, "low"), Is(P, "high")), "low", "добавлено"),
    Rule(And(Is(P, "low"), Is(H, "medium")), "medium", "добавлено"),
    Rule(And(Is(T, "high"), Is(H, "high")), "high", "добавлено"),
]

FORECASTS = {
    "low": "Осадки маловероятны, зонт не понадобится.",
    "medium": "Возможны кратковременные осадки, зонт лучше взять с собой.",
    "high": "Осадки очень вероятны: возьмите зонт и непромокаемую одежду.",
}


def precipitation_kind(temperature):
    if temperature < -2:
        return "снег"
    if temperature <= 3:
        return "мокрый снег или дождь со снегом"
    return "дождь"


@dataclass
class Result:
    inputs: dict
    memberships: dict    # переменная -> терм -> степень
    strengths: list      # сила каждого правила, в порядке RULES
    term_levels: dict    # выходной терм -> уровень среза (max сил его правил)
    universe: np.ndarray
    aggregated: np.ndarray
    value: float         # центроид, %
    category: str        # выходной терм с наибольшей принадлежностью центроида

    def forecast(self):
        text = FORECASTS[self.category]
        if self.category != "low":
            text += f" Вероятный вид осадков: {precipitation_kind(self.inputs['temperature'])}."
        return text


def infer(temperature, humidity, pressure, rules=RULES):
    inputs = {"temperature": temperature, "humidity": humidity, "pressure": pressure}
    memberships = {name: VARIABLES[name].fuzzify(value) for name, value in inputs.items()}

    strengths = [rule.condition.strength(memberships) for rule in rules]

    term_levels = {term: 0.0 for term in PRECIPITATION.terms}
    for rule, strength in zip(rules, strengths):
        term_levels[rule.output] = max(term_levels[rule.output], strength)

    universe = PRECIPITATION.universe()
    aggregated = np.zeros_like(universe)
    for term, (_, points) in PRECIPITATION.terms.items():
        clipped = np.minimum(trapezoid(universe, *points), term_levels[term])
        aggregated = np.maximum(aggregated, clipped)

    value = centroid(universe, aggregated)
    output_memberships = PRECIPITATION.fuzzify(value)
    category = max(output_memberships, key=output_memberships.get)
    return Result(inputs, memberships, strengths, term_levels, universe, aggregated, value, category)


def centroid(x, mu):
    area = np.trapezoid(mu, x)
    if area == 0:
        raise ValueError("ни одно правило не сработало: выходное множество пустое")
    return float(np.trapezoid(x * mu, x) / area)


def parse_value(raw, variable):
    """Строка из поля ввода -> (число, None) или (None, текст ошибки)."""
    text = (raw or "").strip().replace(",", ".")
    if not text:
        return None, f"{variable.title}: введите значение."
    try:
        value = float(text)
    except ValueError:
        return None, f"{variable.title}: «{raw.strip()}» - не число."
    if not math.isfinite(value):
        return None, f"{variable.title}: «{raw.strip()}» - не число."
    if not variable.low <= value <= variable.high:
        return None, (f"{variable.title}: значение {value:g} {variable.unit} вне диапазона "
                      f"от {variable.low:g} до {variable.high:g} {variable.unit}.")
    return value, None


def parse_inputs(raw):
    """raw: имя переменной -> строка. Возвращает (значения, ошибки), ошибки по именам переменных."""
    values, errors = {}, {}
    for variable in INPUTS:
        value, error = parse_value(raw.get(variable.name), variable)
        if error:
            errors[variable.name] = error
        else:
            values[variable.name] = value
    return values, errors


SCENARIOS = {
    "Зимний циклон": (-5, 90, 985),
    "Летняя гроза": (30, 85, 1003),
    "Пасмурный день": (12, 65, 1012),
    "Жаркий сухой день": (32, 25, 1025),
    "Ясный мороз": (-15, 40, 1035),
}


def plot_inputs(result=None):
    """Функции принадлежности трёх входов; если есть результат - отметка введённого значения."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    for ax, variable in zip(axes, INPUTS):
        x = variable.universe()
        for term, (label, points) in variable.terms.items():
            line, = ax.plot(x, trapezoid(x, *points), label=label, linewidth=2)
            if result:
                value = result.inputs[variable.name]
                degree = result.memberships[variable.name][term]
                if degree > 0:
                    ax.plot([variable.low, value], [degree, degree], ":", color=line.get_color())
                    ax.annotate(f"{degree:.2f}", (value, degree), textcoords="offset points",
                                xytext=(6, 4), color=line.get_color(), fontsize=9, fontweight="bold")
        if result:
            ax.axvline(result.inputs[variable.name], color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{variable.title}, {variable.unit}")
        ax.set_xlim(variable.low, variable.high)
        ax.locator_params(axis="x", nbins=7)
        ax.set_ylim(0, 1.1)
        ax.legend(loc="center right", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("степень принадлежности")
    fig.tight_layout()
    return fig


def plot_output(result=None):
    """Выходные термы, срезанные силой правил, агрегированное множество и центроид."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = PRECIPITATION.universe()
    for term, (label, points) in PRECIPITATION.terms.items():
        mu = trapezoid(x, *points)
        line, = ax.plot(x, mu, linestyle="--", linewidth=1, label=label)
        if result and result.term_levels[term] > 0:
            ax.fill_between(x, np.minimum(mu, result.term_levels[term]), alpha=0.25, color=line.get_color())
    if result:
        ax.plot(x, result.aggregated, color="black", linewidth=2, label="агрегация")
        ax.axvline(result.value, color="red", linewidth=2, label=f"центроид = {result.value:.1f} %")
    ax.set_title(f"{PRECIPITATION.title}, %")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("степень принадлежности")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_surface(temperature=20):
    """Вероятность осадков по влажности и давлению при фиксированной температуре."""
    import matplotlib.pyplot as plt

    humidity = np.linspace(HUMIDITY.low, HUMIDITY.high, 51)
    pressure = np.linspace(PRESSURE.low, PRESSURE.high, 41)
    z = np.array([[infer(temperature, h, p).value for h in humidity] for p in pressure])

    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.pcolormesh(humidity, pressure, z, cmap="Blues", vmin=0, vmax=100, shading="auto")
    contours = ax.contour(humidity, pressure, z, levels=[35, 50, 65], colors="black", linewidths=0.8)
    ax.clabel(contours, fmt="%d %%", fontsize=8)
    fig.colorbar(image, label="вероятность осадков, %")
    ax.set_xlabel("влажность, %")
    ax.set_ylabel("давление, гПа")
    ax.set_title(f"Вероятность осадков при температуре {temperature} °C")
    fig.tight_layout()
    return fig


def report(result):
    lines = []
    for variable in INPUTS:
        degrees = ", ".join(f"{variable.label(t)} {d:.2f}"
                            for t, d in result.memberships[variable.name].items())
        lines.append(f"{variable.title} = {result.inputs[variable.name]:g} {variable.unit}: {degrees}")
    lines.append("")
    lines.append("Сработавшие правила:")
    for i, (rule, strength) in enumerate(zip(RULES, result.strengths), 1):
        if strength > 0:
            lines.append(f"  {i:>2}. [{strength:.2f}] {rule.text()}")
    lines.append("")
    levels = ", ".join(f"{PRECIPITATION.label(t)} {v:.2f}" for t, v in result.term_levels.items())
    lines.append(f"Срез выходных термов: {levels}")
    lines.append(f"Вероятность осадков (центроид): {result.value:.1f} %")
    lines.append(f"Категория: {PRECIPITATION.label(result.category)}")
    lines.append(f"Прогноз: {result.forecast()}")
    return "\n".join(lines)


def print_scenarios():
    print(f"{'Сценарий':20}{'T, °C':>7}{'H, %':>7}{'P, гПа':>8}{'Осадки, %':>11}  Категория")
    for name, (t, h, p) in SCENARIOS.items():
        result = infer(t, h, p)
        print(f"{name:20}{t:>7g}{h:>7g}{p:>8g}{result.value:>11.1f}  {PRECIPITATION.label(result.category)}")


def save_figures():
    example = infer(20, 65, 1012)
    plot_inputs().savefig("membership.png", dpi=80)
    plot_output().savefig("output_terms.png", dpi=80)
    plot_inputs(example).savefig("example_inputs.png", dpi=80)
    plot_output(example).savefig("example_output.png", dpi=80)
    plot_surface().savefig("surface.png", dpi=80)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Нечёткий прогноз вероятности осадков (Мамдани)")
    parser.add_argument("values", nargs="*", metavar="T H P",
                        help="температура, °C; влажность, %%; давление, гПа")
    parser.add_argument("--scenarios", action="store_true", help="прогнать тестовые сценарии")
    parser.add_argument("--save-figures", action="store_true", help="сохранить графики для отчёта")
    args = parser.parse_args(argv)

    if args.scenarios:
        print_scenarios()
        return
    if args.save_figures:
        save_figures()
        return
    if len(args.values) != 3:
        parser.error("нужно три значения: температура, влажность, давление")

    values, errors = parse_inputs(dict(zip(VARIABLES, args.values)))
    if errors:
        parser.error(" ".join(errors.values()))
    print(report(infer(**values)))


if __name__ == "__main__":
    main()
