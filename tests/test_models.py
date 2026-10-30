import math
import random
import unittest

from complexity_analyzer.models import (FUNCS, best_fit, complexity_function, doubling_ratios, fit_model,
                                        loglog_slope)
from complexity_analyzer.timing import geometric_sizes, measure_callable, parse_sizes


def synth(model, sizes, c=1e-8, overhead=0.0, noise=0.0, seed=1):
    rng = random.Random(seed)
    f = FUNCS[model]
    return [(n, (overhead + c * f(n)) * (1 + rng.uniform(-noise, noise))) for n in sizes]


SIZES = geometric_sizes(1000, 256000)


class TestFitting(unittest.TestCase):
    def test_recovers_each_polynomial_model(self):
        for model in ("O(n)", "O(n log n)", "O(n^2)", "O(n sqrt n)", "O(n^3)"):
            with self.subTest(model=model):
                best, _ = best_fit(synth(model, SIZES))
                self.assertEqual(best.model, model)

    def test_with_overhead_and_noise(self):
        pts = synth("O(n log n)", SIZES, c=2e-8, overhead=0.03, noise=0.02)
        best, ranking = best_fit(pts)
        self.assertIn(best.model, ("O(n log n)", "O(n)"))
        self.assertAlmostEqual(best.a, 0.03, delta=0.02)
        pts = synth("O(n^2)", SIZES[:6], c=1e-9, overhead=0.03, noise=0.02)
        self.assertEqual(best_fit(pts)[0].model, "O(n^2)")

    def test_constant_and_log(self):
        pts = [(n, 0.05) for n in SIZES]
        self.assertEqual(best_fit(pts)[0].model, "O(1)")
        pts = synth("O(log n)", geometric_sizes(2, 2 ** 40, 16), c=1e-3)
        self.assertEqual(best_fit(pts, intercept=False)[0].model, "O(log n)")

    def test_exponential(self):
        pts = synth("O(2^n)", list(range(10, 26, 2)), c=1e-7)
        self.assertEqual(best_fit(pts)[0].model, "O(2^n)")

    def test_fit_parameters(self):
        f = fit_model("O(n)", [(n, 0.5 + 2e-6 * n) for n in SIZES])
        self.assertAlmostEqual(f.a, 0.5, places=6)
        self.assertAlmostEqual(f.c, 2e-6, places=12)
        self.assertLess(f.error, 1e-9)
        self.assertAlmostEqual(f.predict(10 ** 6), 2.5, places=6)
        self.assertEqual(fit_model("O(2^n)", [(5000, 1.0), (6000, 2.0)]).error, float("inf"))

    def test_slope_and_doubling(self):
        pts = synth("O(n^2)", SIZES)
        self.assertAlmostEqual(loglog_slope(pts), 2.0, places=6)
        ratios = doubling_ratios(pts)
        self.assertTrue(all(abs(r - 4.0) < 1e-6 for _, _, r in ratios))

    def test_complexity_strings(self):
        self.assertEqual(complexity_function("O(n^2)")(10), 100)
        self.assertAlmostEqual(complexity_function("n log n")(1024), 10240)
        self.assertAlmostEqual(complexity_function("O(n log^2 n)")(1024), 102400)
        self.assertAlmostEqual(complexity_function("n sqrt n")(100), 1000)
        self.assertEqual(complexity_function("2^n")(10), 1024)
        self.assertEqual(complexity_function("n!")(5), 120)
        self.assertEqual(complexity_function("O(1)")(10 ** 9), 1)
        self.assertEqual(complexity_function("3 * n")(4), 12)
        with self.assertRaises(ValueError):
            complexity_function("O(banana)")


class TestTiming(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(geometric_sizes(1, 16), [1, 2, 4, 8, 16])
        self.assertEqual(parse_sizes("100:800"), [100, 200, 400, 800])
        self.assertEqual(parse_sizes("10,30,20"), [10, 20, 30])
        self.assertEqual(parse_sizes("1e3:4e3:2"), [1000, 2000, 4000])

    def test_measure_callable_quadratic_vs_linear(self):
        def quadratic(n):
            s = 0
            for i in range(n):
                for j in range(n):
                    s += i ^ j
            return s
        sizes = [100, 200, 400, 800]
        pts = measure_callable(quadratic, lambda n, rng: n, sizes, repeats=2)
        self.assertEqual([n for n, _ in pts], sizes)
        self.assertGreater(loglog_slope(pts), 1.5)
        pts = measure_callable(sum, lambda n, rng: list(range(n)), [20000, 40000, 80000, 160000], repeats=3)
        self.assertLess(loglog_slope(pts), 1.5)

    def test_budget_stops_early(self):
        pts = measure_callable(lambda n: sum(range(n)), lambda n, rng: n, [10, 100, 1000], budget=-1)
        self.assertEqual(len(pts), 1)


if __name__ == "__main__":
    unittest.main()
