import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from boids import (N_BIRDS, PRESETS, STEPS, App, Flock, Params, flock_stats,
                   group_sizes, limit, pairwise, polarization, run, step, steering)

P = Params()


def birds(*points):
    return np.array(points, dtype=float)


class Neighbors(unittest.TestCase):
    def test_offset_points_from_i_to_j(self):
        offsets, dist = pairwise(birds((10, 10), (13, 14)), 100)
        np.testing.assert_allclose(offsets[0, 1], (3, 4))
        np.testing.assert_allclose(offsets[1, 0], (-3, -4))
        self.assertAlmostEqual(dist[0, 1], 5)

    def test_shortest_way_goes_through_edge(self):
        offsets, dist = pairwise(birds((1, 50), (99, 50)), 100)
        np.testing.assert_allclose(offsets[0, 1], (-2, 0))
        self.assertAlmostEqual(dist[0, 1], 2)


class Rules(unittest.TestCase):
    def test_cohesion_points_to_center_of_neighbors(self):
        pos = birds((50, 50), (54, 50), (50, 54))
        cohesion, _, _ = steering(pos, np.zeros((3, 2)), P)
        np.testing.assert_allclose(cohesion[0], (2, 2))

    def test_cohesion_works_across_edge(self):
        cohesion, _, _ = steering(birds((1, 50), (95, 50)), np.zeros((2, 2)), P)
        np.testing.assert_allclose(cohesion[0], (-6, 0))

    def test_birds_beyond_radius_are_ignored(self):
        pos = birds((10, 10), (10 + P.radius + 1, 10))
        vel = birds((1, 0), (0, 1))
        for vector in steering(pos, vel, P):
            np.testing.assert_allclose(vector, 0)

    def test_alignment_is_difference_with_mean_velocity(self):
        pos = birds((50, 50), (55, 50), (50, 55))
        vel = birds((1, 0), (0, 1), (0, -1))
        _, alignment, _ = steering(pos, vel, P)
        np.testing.assert_allclose(alignment[0], (-1, 0))

    def test_separation_pushes_away(self):
        _, _, separation = steering(birds((50, 50), (52, 50)), np.zeros((2, 2)), P)
        np.testing.assert_allclose(separation[0], (-0.5, 0))
        np.testing.assert_allclose(separation[1], (0.5, 0))

    def test_separation_stronger_when_closer(self):
        _, _, near = steering(birds((50, 50), (51, 50)), np.zeros((2, 2)), P)
        _, _, far = steering(birds((50, 50), (52.5, 50)), np.zeros((2, 2)), P)
        self.assertGreater(np.linalg.norm(near[0]), np.linalg.norm(far[0]))

    def test_separation_only_inside_its_radius(self):
        pos = birds((50, 50), (50 + P.separation_radius + 1, 50))
        _, _, separation = steering(pos, np.zeros((2, 2)), P)
        np.testing.assert_allclose(separation, 0)


class Step(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.pos = rng.uniform(0, 100, (40, 2))
        self.vel = rng.uniform(-3, 3, (40, 2))

    def test_limit_keeps_direction(self):
        np.testing.assert_allclose(limit(birds((3, 4), (0.3, 0.4)), 1), [(0.6, 0.8), (0.3, 0.4)])

    def test_speed_stays_in_bounds(self):
        _, vel = step(self.pos, self.vel, P)
        speed = np.linalg.norm(vel, axis=1)
        self.assertTrue(np.all(speed <= P.max_speed + 1e-9))
        self.assertTrue(np.all(speed >= P.min_speed - 1e-9))

    def test_acceleration_is_limited(self):
        params = replace(P, w_cohesion=10, w_alignment=10, w_separation=10, max_speed=100, min_speed=0)
        vel = limit(self.vel, 1)
        _, new_vel = step(self.pos, vel, params)
        self.assertTrue(np.all(np.linalg.norm(new_vel - vel, axis=1) <= params.max_accel + 1e-9))

    def test_bird_wraps_around_edge(self):
        pos, _ = step(birds((99.5, 0.2)), birds((0.8, -0.5)), P)
        np.testing.assert_allclose(pos[0], (0.3, 99.7))

    def test_positions_stay_inside_field(self):
        flock = Flock(params=Params())
        for _ in range(200):
            flock.step()
            self.assertTrue(np.all((flock.pos >= 0) & (flock.pos < 100)))


class Stats(unittest.TestCase):
    def test_polarization(self):
        self.assertAlmostEqual(polarization(birds((1, 0), (2, 0), (0.5, 0))), 1)
        self.assertAlmostEqual(polarization(birds((1, 0), (-1, 0))), 0)

    def test_group_sizes(self):
        pos = birds((10, 10), (15, 10), (20, 10), (60, 60), (65, 60), (30, 90))
        self.assertEqual(group_sizes(pos, 100), [3, 2, 1])

    def test_group_joins_across_edge(self):
        self.assertEqual(group_sizes(birds((1, 50), (97, 50)), 100), [2])

    def test_flock_stats(self):
        pos = birds((10, 10), (10.5, 10), (50, 50))
        stats = flock_stats(pos, birds((1, 0), (1, 0), (1, 0)), 100)
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["largest"], 2)
        self.assertAlmostEqual(stats["min_distance"], 0.5)
        self.assertEqual(stats["collisions"], 1)


class Simulation(unittest.TestCase):
    def test_same_seed_same_flight(self):
        a, b = Flock(seed=7), Flock(seed=7)
        for _ in range(50):
            a.step()
            b.step()
        np.testing.assert_array_equal(a.pos, b.pos)

    def test_reset_returns_to_start(self):
        flock = Flock(seed=3)
        start = flock.pos.copy()
        for _ in range(10):
            flock.step()
        flock.reset(3)
        np.testing.assert_array_equal(flock.pos, start)
        self.assertEqual(flock.steps, 0)

    def test_defaults_meet_requirements(self):
        self.assertGreaterEqual(N_BIRDS, 20)
        self.assertGreaterEqual(STEPS, 500)

    def test_default_flock_gathers_into_one_group(self):
        result = run(Params(), steps=STEPS)
        self.assertEqual(result["groups"], 1)
        self.assertGreater(result["polarization"], 0.95)
        self.assertLess(result["collisions"], 0.1)

    def test_without_separation_birds_collide(self):
        result = run(Params(w_separation=0), steps=600)
        self.assertGreater(result["collisions"], 10)


class Window(unittest.TestCase):
    def setUp(self):
        self.app = App(Flock())

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close("all")

    def test_frames_move_flock(self):
        start = self.app.flock.steps
        for frame in range(5):
            self.app.update(frame)
        self.assertEqual(self.app.flock.steps, start + 5)

    def test_pause(self):
        self.app.on_key(SimpleNamespace(key=" "))
        start = self.app.flock.steps
        self.app.update(0)
        self.assertEqual(self.app.flock.steps, start)

    def test_preset_sets_params_and_sliders(self):
        self.app.on_key(SimpleNamespace(key="4"))
        self.assertEqual(self.app.flock.params.radius, PRESETS["4"][1].radius)
        self.assertEqual(self.app.sliders["radius"].val, PRESETS["4"][1].radius)
        self.assertEqual(self.app.preset_name, PRESETS["4"][0])

    def test_slider_changes_param(self):
        self.app.sliders["w_separation"].set_val(0.7)
        self.assertEqual(self.app.flock.params.w_separation, 0.7)
        self.assertEqual(self.app.preset_name, "Свои параметры")

    def test_presets_are_not_shared_with_flock(self):
        self.app.on_key(SimpleNamespace(key="1"))
        self.app.sliders["radius"].set_val(33)
        self.assertEqual(PRESETS["1"][1].radius, Params().radius)


class CommandLine(unittest.TestCase):
    def run_script(self, *args):
        script = Path(__file__).with_name("boids.py")
        return subprocess.run([sys.executable, str(script), *args],
                              capture_output=True, text=True, check=True).stdout

    def test_headless_default_params(self):
        out = self.run_script("--headless")
        self.assertIn("1000", out)

    def test_custom_params(self):
        out = self.run_script("--headless", "--birds", "25", "--steps", "100", "--radius", "5", "--separation", "0.3")
        self.assertIn("Птиц: 25", out)
        self.assertIn("radius=5.0", out)


if __name__ == "__main__":
    unittest.main()
