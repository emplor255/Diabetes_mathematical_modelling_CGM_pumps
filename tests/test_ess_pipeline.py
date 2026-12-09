import unittest

import numpy as np
import pandas as pd

from diabetes_paper.ess_fitting import MealFitProblem, ReducedFitProblem
from diabetes_paper.ess_pipeline import ESSFitConfig, fit_participant_ess
from diabetes_paper.estimation import FitConfig
from diabetes_paper.fast_model import simulate_glucose_batch
from diabetes_paper.model import simulate_reduced_model

TIMES = np.arange(0.0, 151.0, 5.0) / 60.0


class ReducedProblemTest(unittest.TestCase):
    def test_batch_prediction_matches_analytic_model(self):
        p = ReducedFitProblem([TIMES, TIMES[:20]], [np.zeros(31), np.zeros(20)],
                              np.array([90.0, 100.0]), 85.0)
        rng = np.random.default_rng(0)
        for k in range(4):
            th = np.r_[rng.uniform(0.05, 10), rng.uniform(0.01, 10), rng.uniform(1, 500, 2),
                       rng.uniform(0, 0.75, 2)]
            if k == 0:
                th[1] = th[0]  # alpha == clearance branch
            pred = p.predict(p.encode(th))[0]
            for e, t in enumerate([TIMES, TIMES[:20]]):
                ref = simulate_reduced_model(t, th[0], th[1], th[2 + e], th[4 + e],
                                             [90.0, 100.0][e], 85.0)
                np.testing.assert_allclose(pred[e, :len(t)], ref, atol=1e-9)


class SoftL1Test(unittest.TestCase):
    def test_cost_matches_local_solver_cost(self):
        theta = np.array([1.5, 0.02, 0.5, 5.0, 2.0])
        y = simulate_glucose_batch(theta[None], [[100.0]], [[0.25]], [85.0], 85.0, TIMES[None])
        y = y[0, 0] + np.random.default_rng(1).normal(0, 5, len(TIMES))
        p = MealFitProblem([TIMES], [y], np.array([85.0]), 85.0, loss="soft_l1")
        z, f, _ = p.local_solver(50)(p.encode(np.r_[theta, 100.0, 0.25])[0])
        self.assertAlmostEqual(f, p.cost(z[None])[0], places=8)
        r2 = p.residuals(z[None]) ** 2
        self.assertLess(p.cost(z[None])[0], np.sum(r2))  # robust loss down-weights


class FitParticipantESSTest(unittest.TestCase):
    def test_output_tables_match_two_stage_structure(self):
        theta = np.array([1.5, 0.02, 0.5, 5.0, 2.0])
        rows = []
        for e, (amp, tau, g0) in enumerate([(80.0, 0.2, 88.0), (150.0, 0.35, 92.0)]):
            t_all = np.arange(-30.0, 151.0, 5.0)
            post = t_all[t_all >= 0] / 60.0
            g = simulate_glucose_batch(theta[None], [[amp]], [[tau]], [g0], 88.0, post[None])[0, 0]
            glucose = np.r_[np.full((t_all < 0).sum(), 88.0), g]
            for t, v in zip(t_all, glucose):
                rows.append({"userID": "x", "event_id": f"x__M_{e}", "Meal": f"M {e}",
                             "meal_type": "M", "relative_min": t, "glucose": v, "weight": 1.0,
                             "status": "Healthy", "type_code": 0.0, "age": 30.0, "usable": True})
        frame = pd.DataFrame(rows)
        out = fit_participant_ess("x", frame, FitConfig(),
                                  ESSFitConfig(evals_per_variable=60, min_evals=600,
                                               local_max_nfev=60))
        self.assertEqual(set(out), {"participant", "events", "predictions", "comparison"})
        self.assertEqual(len(out["events"]), 2)
        self.assertEqual(len(out["comparison"]), 2)
        self.assertEqual(len(out["predictions"]), 2 * 31)
        self.assertLess(out["participant"]["rmse_proposed"], 1.0)
        self.assertEqual(out["participant"]["optimizer"], "eSS-LOG")


class SnapDelayTest(unittest.TestCase):
    def test_bound_clipped_delay_no_longer_breaks_simulate_meal(self):
        from diabetes_paper.ess_pipeline import _snap_delay
        from diabetes_paper.model import simulate_meal
        delay = _snap_delay(0.75 - 1e-12, TIMES)
        self.assertEqual(delay, 0.75)
        simulate_meal(TIMES, [1.5, 0.02, 0.5, 5.0, 2.0], 100.0, delay, 85.0, 85.0)
        self.assertEqual(_snap_delay(0.3, TIMES), 0.3)


if __name__ == "__main__":
    unittest.main()
