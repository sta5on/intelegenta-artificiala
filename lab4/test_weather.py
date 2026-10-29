import itertools
import os
import subprocess
import sys
import unittest
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from weather import (HUMIDITY, INPUTS, PRECIPITATION, PRESSURE, RULES, SCENARIOS, TEMPERATURE, And, Is,
                     Or, centroid, infer, parse_inputs, parse_value, precipitation_kind, trapezoid)

HERE = Path(__file__).parent


class Membership(unittest.TestCase):
    def test_trapezoid_shape(self):
        x = [0, 1, 2, 3, 4, 5, 6]
        np.testing.assert_allclose(trapezoid(x, 1, 3, 4, 6), [0, 0, 0.5, 1, 1, 0.5, 0])

    def test_triangle(self):
        np.testing.assert_allclose(trapezoid([20, 35, 50, 65, 80], 20, 50, 50, 80), [0, 0.5, 1, 0.5, 0])

    def test_shoulders_hold_one_at_range_edges(self):
        self.assertEqual(TEMPERATURE.fuzzify(-20)["low"], 1)
        self.assertEqual(TEMPERATURE.fuzzify(40)["high"], 1)

    def test_example_from_assignment(self):
        degrees = TEMPERATURE.fuzzify(20)
        self.assertAlmostEqual(degrees["low"], 0.0)
        self.assertAlmostEqual(degrees["moderate"], 0.8)
        self.assertAlmostEqual(degrees["high"], 0.2)

    def test_input_terms_overlap_and_sum_to_one(self):
        # соседние термы входов перекрываются так, что в каждой точке сумма степеней равна 1
        for variable in INPUTS:
            for x in variable.universe(241):
                self.assertAlmostEqual(sum(variable.fuzzify(x).values()), 1, msg=f"{variable.title} {x}")

    def test_every_value_belongs_to_some_term(self):
        for variable in [*INPUTS, PRECIPITATION]:
            for x in variable.universe(241):
                self.assertGreater(max(variable.fuzzify(x).values()), 0)


class Operators(unittest.TestCase):
    MU = {"temperature": {"low": 0.3, "high": 0.9}, "humidity": {"high": 0.6}}

    def test_and_is_min(self):
        self.assertEqual(And(Is(TEMPERATURE, "low"), Is(HUMIDITY, "high")).strength(self.MU), 0.3)

    def test_or_is_max(self):
        self.assertEqual(Or(Is(TEMPERATURE, "low"), Is(TEMPERATURE, "high")).strength(self.MU), 0.9)

    def test_nested(self):
        condition = And(Is(HUMIDITY, "high"), Or(Is(TEMPERATURE, "low"), Is(TEMPERATURE, "high")))
        self.assertEqual(condition.strength(self.MU), 0.6)
        self.assertEqual(condition.text(), "влажность высокая И (температура низкая ИЛИ температура высокая)")


class Rules(unittest.TestCase):
    def test_at_least_nine_rules_with_and_and_or(self):
        self.assertGreaterEqual(len(RULES), 9)
        self.assertTrue(any(isinstance(r.condition, And) for r in RULES))
        self.assertTrue(any(" ИЛИ " in r.condition.text() for r in RULES))

    def test_rules_from_assignment_come_first(self):
        self.assertEqual([r.source for r in RULES[:9]], ["задание"] * 9)

    def test_every_term_combination_fires_a_rule(self):
        # в «чистой» точке каждого терма степень принадлежности равна 1
        peaks = {v.name: {t: (points[1] + points[2]) / 2 for t, (_, points) in v.terms.items()} for v in INPUTS}
        for t, h, p in itertools.product(*(peaks[v.name].items() for v in INPUTS)):
            result = infer(t[1], h[1], p[1])
            self.assertGreater(max(result.strengths), 0, msg=f"{t[0]}, {h[0]}, {p[0]}")

    def test_no_empty_output_on_grid(self):
        for t in np.linspace(TEMPERATURE.low, TEMPERATURE.high, 25):
            for h in np.linspace(HUMIDITY.low, HUMIDITY.high, 21):
                for p in np.linspace(PRESSURE.low, PRESSURE.high, 17):
                    self.assertGreater(max(infer(t, h, p).strengths), 0, msg=f"{t}, {h}, {p}")


class Inference(unittest.TestCase):
    def test_centroid_of_symmetric_shape_is_its_middle(self):
        x = np.linspace(0, 100, 1001)
        self.assertAlmostEqual(centroid(x, trapezoid(x, 20, 40, 60, 80)), 50)

    def test_centroid_of_empty_set_fails(self):
        x = np.linspace(0, 100, 11)
        with self.assertRaises(ValueError):
            centroid(x, np.zeros_like(x))

    def test_worked_example(self):
        result = infer(20, 65, 1012)
        self.assertEqual([i + 1 for i, s in enumerate(result.strengths) if s > 0], [2, 6, 9, 12])
        self.assertAlmostEqual(result.term_levels["medium"], 0.75)
        self.assertAlmostEqual(result.term_levels["high"], 0.25)
        self.assertAlmostEqual(result.value, 56.6, places=1)
        self.assertEqual(result.category, "medium")

    def test_aggregation_is_max_of_clipped_terms(self):
        result = infer(20, 65, 1012)
        x = result.universe
        expected = np.maximum(np.minimum(trapezoid(x, *PRECIPITATION.terms["medium"][1]), 0.75),
                              np.minimum(trapezoid(x, *PRECIPITATION.terms["high"][1]), 0.25))
        np.testing.assert_allclose(result.aggregated, expected)

    # На стыках термов сила правил перетекает между выходными термами, и центроид
    # может сдвинуться против тренда. Это свойство Мамдани (есть и на 9 правилах задания),
    # поэтому проверяем тренд с допуском 1 процентный пункт.
    def test_more_humidity_does_not_lower_probability(self):
        for t in np.linspace(-20, 40, 13):
            for p in np.linspace(970, 1050, 9):
                values = np.array([infer(t, h, p).value for h in np.linspace(0, 100, 51)])
                self.assertGreater(np.diff(values).min(), -1, msg=f"T={t}, P={p}")

    def test_higher_pressure_does_not_raise_probability(self):
        for t in np.linspace(-20, 40, 13):
            for h in np.linspace(0, 100, 11):
                values = np.array([infer(t, h, p).value for p in np.linspace(970, 1050, 41)])
                self.assertLess(np.diff(values).max(), 1, msg=f"T={t}, H={h}")

    def test_result_stays_in_range(self):
        for t, h, p in itertools.product([-20, 0, 20, 40], [0, 50, 100], [970, 1010, 1050]):
            self.assertTrue(0 <= infer(t, h, p).value <= 100)


class Scenarios(unittest.TestCase):
    EXPECTED = {
        "Зимний циклон": "high",
        "Летняя гроза": "high",
        "Пасмурный день": "medium",
        "Жаркий сухой день": "low",
        "Ясный мороз": "low",
    }

    def test_scenarios(self):
        self.assertGreaterEqual(len(SCENARIOS), 3)
        for name, values in SCENARIOS.items():
            self.assertEqual(infer(*values).category, self.EXPECTED[name], msg=name)

    def test_forecast_text(self):
        self.assertIn("маловероятны", infer(*SCENARIOS["Жаркий сухой день"]).forecast())
        self.assertIn("снег", infer(*SCENARIOS["Зимний циклон"]).forecast())
        self.assertIn("дождь", infer(*SCENARIOS["Летняя гроза"]).forecast())

    def test_precipitation_kind(self):
        self.assertEqual(precipitation_kind(-10), "снег")
        self.assertIn("мокрый", precipitation_kind(1))
        self.assertEqual(precipitation_kind(10), "дождь")


class Validation(unittest.TestCase):
    def test_valid_numbers(self):
        self.assertEqual(parse_value("12.5", TEMPERATURE), (12.5, None))
        self.assertEqual(parse_value(" 12,5 ", TEMPERATURE), (12.5, None))
        self.assertEqual(parse_value("-20", TEMPERATURE), (-20, None))

    def test_bad_values(self):
        for raw, fragment in [("", "введите"), ("   ", "введите"), (None, "введите"),
                              ("abc", "не число"), ("nan", "не число"), ("inf", "не число"),
                              ("41", "вне диапазона"), ("-20.1", "вне диапазона")]:
            value, error = parse_value(raw, TEMPERATURE)
            self.assertIsNone(value, raw)
            self.assertIn(fragment, error, raw)

    def test_incomplete_input(self):
        values, errors = parse_inputs({"temperature": "10", "humidity": ""})
        self.assertEqual(values, {"temperature": 10})
        self.assertEqual(set(errors), {"humidity", "pressure"})


class WebApp(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest
        self.at = AppTest.from_file(str(HERE / "app.py"), default_timeout=30).run()

    def fill(self, temperature, humidity, pressure):
        for key, value in zip(["temperature", "humidity", "pressure"], [temperature, humidity, pressure]):
            self.at.text_input(key=key).input(value)
        self.at.button[-1].click().run()

    def test_starts_without_errors(self):
        self.assertFalse(self.at.exception)
        self.assertEqual(len(self.at.metric), 0)

    def test_calculation_and_recalculation(self):
        self.fill("20", "65", "1012")
        self.assertEqual([m.value for m in self.at.metric], ["56.6 %", "средняя"])
        self.fill("32", "25", "1025")
        self.assertEqual([m.value for m in self.at.metric], ["15.6 %", "низкая"])

    def test_bad_input_shows_errors_and_no_result(self):
        self.fill("20", "abc", "")
        self.assertEqual([e.value for e in self.at.error],
                         ["Влажность: «abc» - не число.", "Давление: введите значение."])
        self.assertEqual(len(self.at.metric), 0)

    def test_scenario_button_fills_and_calculates(self):
        self.at.button[0].click().run()
        self.assertEqual(self.at.text_input(key="temperature").value, "-5")
        self.assertEqual(self.at.metric[1].value, "высокая")


class CommandLine(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run([sys.executable, str(HERE / "weather.py"), *args], capture_output=True, text=True)

    def test_calculation(self):
        out = self.run_script("20", "65", "1012")
        self.assertEqual(out.returncode, 0)
        self.assertIn("56.6 %", out.stdout)

    def test_bad_input(self):
        out = self.run_script("20", "abc", "1012")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("не число", out.stderr)


if __name__ == "__main__":
    unittest.main()
