import unittest

import numpy as np

from diabetes_paper.control import ControlConfig, simulate_piecewise_control
from diabetes_paper.control_sensitivity import DoseProblem, perturbed, simulate, total_dose

ROW = {"alpha": 2.2, "beta0": 1e-4, "beta1": 0.23, "gamma": 10.0, "delta": 2.07,
       "reference_glucose": 117.0, "median_meal_amplitude": 48.0,
       "median_absorption_delay_min": 16.0}


class ControlSensitivityTest(unittest.TestCase):
    def test_simulator_matches_pipeline_control_simulator(self):
        u = np.linspace(0.0, 10.0, 10)
        problem = DoseProblem.from_participant(ROW)
        _, mine, _ = simulate(problem, u)
        _, ref, _ = simulate_piecewise_control(
            [ROW[k] for k in ("alpha", "beta0", "beta1", "gamma", "delta")], 117.0, 48.0,
            16.0 / 60.0, u)
        np.testing.assert_array_equal(mine, ref)

    def test_total_dose_is_integral_of_piecewise_constant_control(self):
        cfg = ControlConfig()
        self.assertAlmostEqual(total_dose(np.ones(10), cfg), cfg.horizon_hours)
        self.assertAlmostEqual(total_dose(np.full(10, 20.0), cfg), 10.0 * cfg.horizon_hours)

    def test_beta2_conventions(self):
        problem = DoseProblem.from_participant(ROW)
        independent = perturbed(problem, "beta1", 1.01, "independent")
        derived = perturbed(problem, "beta1", 1.01, "derived")
        self.assertEqual(independent.beta2, problem.beta2)
        self.assertNotEqual(derived.beta2, problem.beta2)


if __name__ == "__main__":
    unittest.main()
