import unittest

import numpy as np
from scipy.optimize import minimize

from diabetes_paper.ess import ESSOptions, default_refset_size, ess
from diabetes_paper.ess_fitting import MealFitProblem
from diabetes_paper.estimation import KINETIC_BOUNDS
from diabetes_paper.fast_model import simulate_glucose_batch
from diabetes_paper.model import simulate_meal

TIMES = np.arange(0.0, 151.0, 5.0) / 60.0
THETA = np.array([1.5, 0.02, 0.5, 5.0, 2.0])


class FastModelTest(unittest.TestCase):
    def test_matches_original_simulator(self):
        rng = np.random.default_rng(3)
        lo, hi = np.log(KINETIC_BOUNDS[:, 0]), np.log(KINETIC_BOUNDS[:, 1])
        for _ in range(12):
            p = np.exp(rng.uniform(lo, hi))
            a, tau = float(np.exp(rng.uniform(0, np.log(1000)))), float(rng.uniform(0, 0.75))
            g0, gr = float(rng.uniform(60, 200)), float(rng.uniform(65, 130))
            ref = simulate_meal(TIMES, p, a, tau, g0, gr)[:, 1]
            fast = simulate_glucose_batch(p[None], [[a]], [[tau]], [g0], gr, TIMES[None])[0, 0]
            np.testing.assert_allclose(fast, ref, atol=5e-3)

    def test_candidate_value_does_not_depend_on_batch(self):
        stiff = np.array([1.0, 1.0, 1.0, 10.0, 0.05])  # forces a finer grid level
        single = simulate_glucose_batch(THETA[None], [[90.0]], [[0.2]], [85.0], 85.0, TIMES[None])
        mixed = simulate_glucose_batch(np.vstack([stiff, THETA]), [[90.0], [90.0]],
                                       [[0.2], [0.2]], [85.0], 85.0, TIMES[None])
        np.testing.assert_array_equal(single[0], mixed[1])

    def test_zero_delay_and_meal_time_value(self):
        out = simulate_glucose_batch(THETA[None], [[90.0]], [[0.0]], [97.0], 85.0, TIMES[None])
        self.assertAlmostEqual(out[0, 0, 0], 97.0, places=10)
        ref = simulate_meal(TIMES, THETA, 90.0, 0.0, 97.0, 85.0)[:, 1]
        np.testing.assert_allclose(out[0, 0], ref, atol=5e-3)


class ESSTest(unittest.TestCase):
    def test_refset_size_rule(self):
        self.assertEqual(default_refset_size(7), 10)
        self.assertEqual(default_refset_size(11), 12)

    def test_finds_global_minimum_of_rastrigin(self):
        def rastrigin(x):
            x = np.atleast_2d(x)
            return 10 * x.shape[1] + np.sum(x * x - 10 * np.cos(2 * np.pi * x), axis=1)

        lower, upper = np.full(4, -5.12), np.full(4, 5.12)

        def local(x0):
            r = minimize(lambda x: rastrigin(x)[0], x0, method="L-BFGS-B",
                         bounds=list(zip(lower, upper)))
            return r.x, float(r.fun), int(r.nfev)

        res = ess(rastrigin, lower, upper, ESSOptions(max_evals=20000), local, seed=0)
        self.assertLess(res.fun, 1e-6)
        self.assertGreater(res.n_local, 0)
        self.assertLessEqual(res.nfev, 20000 + 500)


class InitialPointsTest(unittest.TestCase):
    def test_user_point_is_refined_and_kept(self):
        def sphere(x):
            x = np.atleast_2d(x)
            return np.sum((x - 3.0) ** 2, axis=1)

        lower, upper = np.full(3, -5.0), np.full(3, 5.0)
        calls = []

        def local(x0):
            calls.append(np.array(x0))
            r = minimize(lambda x: sphere(x)[0], x0, method="L-BFGS-B",
                         bounds=list(zip(lower, upper)))
            return r.x, float(r.fun), int(r.nfev)

        start = np.array([2.5, 2.5, 2.5])
        res = ess(sphere, lower, upper, ESSOptions(max_evals=500), local, seed=0,
                  initial_points=start)
        np.testing.assert_allclose(calls[0], start)  # first local search starts there
        self.assertLess(res.fun, 1e-8)


class MealFitProblemTest(unittest.TestCase):
    def setUp(self):
        theta = np.r_[THETA, 100.0, 0.25]
        y = simulate_glucose_batch(THETA[None], [[100.0]], [[0.25]], [85.0], 85.0, TIMES[None])
        self.problem = MealFitProblem([TIMES], [y[0, 0]], np.array([85.0]), 85.0)
        self.theta = theta

    def test_encode_decode_round_trip(self):
        z = self.problem.encode(self.theta)
        np.testing.assert_allclose(self.problem.decode(z)[0], self.theta)
        self.assertLess(self.problem.cost(z)[0], 1e-20)

    def test_local_solver_recovers_truth_from_nearby_start(self):
        z0 = self.problem.encode(self.theta)[0] + np.r_[0.05, 0.0, -0.05, 0.05, 0.05, 0.05, 0.02]
        z, f, nfev = self.problem.local_solver(300)(z0)
        self.assertLess(f, 1e-8)
        self.assertGreater(nfev, 0)


class NoisyRecoveryDesignTest(unittest.TestCase):
    def test_noise_per_run_and_observed_initial_glucose(self):
        import pandas as pd
        from run_ess_identifiability import REFERENCE_METHOD, dataset_for, summarize

        args = {"noise_sd": 5.0, "noise_seed": 7, "noise_mode": "per-run"}
        a0 = dataset_for("three_meals", 0, args)[0]
        a0_again = dataset_for("three_meals", 0, args)[0]
        a1 = dataset_for("three_meals", 1, args)[0]
        # same run -> same dataset for every method; different runs -> new noise
        np.testing.assert_array_equal(a0.glucose[1], a0_again.glucose[1])
        self.assertFalse(np.allclose(a0.glucose[1], a1.glucose[1]))
        # initial glucose is the observed (noisy) value at t = 0, as in the pipeline
        np.testing.assert_array_equal(a0.initial_glucose, [g[0] for g in a0.glucose])

        base = {"scenario": "single_meal", "alpha": 1.5, "beta0": 0.02, "beta1": 0.5,
                "gamma": 5.0, "delta": 2.0, "beta2": 226.0, "A1": 100.0, "tau1": 0.25,
                "rmse_mg_dl": 5.0, "elapsed_s": 1.0, "nfev": 1}
        runs = pd.DataFrame([dict(base, method="m1", run=0, cost=10.0, alpha=3.0),
                             dict(base, method="m2", run=0, cost=9.0),
                             dict(base, method="m1", run=1, cost=8.0),
                             dict(base, method="m2", run=1, cost=8.5, alpha=3.0)])
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            summary = summarize(runs, Path(tmp)).set_index("method")
        # reference picks the lowest-cost estimate per dataset: both exact here
        self.assertAlmostEqual(summary.loc[REFERENCE_METHOD, "ARE_alpha_%"], 0.0)
        self.assertAlmostEqual(summary.loc["m1", "ARE_alpha_%"], 50.0)
        self.assertAlmostEqual(summary.loc["m1", "reached_best_known_min"], 0.5)


if __name__ == "__main__":
    unittest.main()
