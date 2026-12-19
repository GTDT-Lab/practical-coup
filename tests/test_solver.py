import math
import pickle
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from solver import Solver
from satcomp_experiment import solve_cdf, solve_times, u_parc, u_exp
from utils import u_satcomp, u_step
from validate import sample_instances, validate


class CappedRunTests(unittest.TestCase):
    def setUp(self):
        self.solver = Solver("my solvers/lingeling", "runsolver")
        self.args = (self.solver.configspace.get_default_configuration(), "an instance.cnf", 7, 1)

    @patch("solver.subprocess.run")
    def test_same_capped_time_distinct_status(self, run):
        for output, expected in [
            (b"s SATISFIABLE\nReal time (s): 5\nCPU time (s): 1\n", (1, True)),
            (b"s UNSATISFIABLE\nCPU time (s): 1.00001\n", (1, False)),
            (b"Maximum CPU time exceeded: sending SIGTERM then SIGKILL\n", (1, False)),
            (b"UNSATISFIABLE\nCPU time (s): 0.99\n", (0.99, True)),
        ]:
            with self.subTest(output=output):
                run.return_value.stdout = output
                self.assertEqual(self.solver.run_capped(*self.args), expected)
                self.assertEqual(self.solver.dorun(*self.args), expected[0])
        command = run.call_args.args[0]
        self.assertIn("my solvers/lingeling", command)
        self.assertEqual(command[-2:], ["--seed=7", "an instance.cnf"])

    @patch("solver.subprocess.run")
    def test_fractional_cap_not_truncated_to_an_earlier_timeout(self, run):
        run.return_value.stdout = b"s SATISFIABLE\nCPU time (s): 1.25\n"
        self.assertEqual(self.solver.run_capped(*self.args[:-1], 1.5), (1.25, True))
        self.assertIn("--cpu-limit=2", run.call_args.args[0])

    @patch("solver.subprocess.run")
    def test_errors_are_not_timeout_observations(self, run):
        for output in [
            b"UNKNOWN\nCPU time (s): 0.5\n",
            b"SATISFIABLE\n", b"SATISFIABLE\nCPU time (s): bad\n",
            b"SATISFIABLE\nCPU time (s): -1\n", b"SATISFIABLE\nCPU time (s): nan\n",
        ]:
            run.return_value.stdout = output
            with self.subTest(output=output), self.assertRaises(RuntimeError):
                self.solver.run_capped(*self.args)
        run.side_effect = subprocess.CalledProcessError(1, "runsolver")
        with self.assertRaises(subprocess.CalledProcessError):
            self.solver.run_capped(*self.args)

    def test_inclusive_deadlines(self):
        late = math.nextafter(1, math.inf)
        self.assertEqual(u_step(1, 1), 1)
        self.assertEqual(u_step(late, 1), 0)
        self.assertEqual(u_satcomp(1, 1, 2), 0.5)
        self.assertEqual(u_satcomp(late, 1, 2), 0)

    def test_sat_competition_timeout_is_not_a_solve_at_the_deadline(self):
        times = solve_times([10, 10, 5000, 10000])
        self.assertEqual([u_step(t, 5000) for t in times], [1, 1, 1, 0])
        self.assertEqual([u_parc(t, 5000, 2) for t in times], [.999, .999, .5, 0])
        self.assertEqual(u_exp(times[-1], 1e-4), math.exp(-.5))
        xs, ys = solve_cdf(times)
        np.testing.assert_array_equal(xs, [0, 10, 5000])
        np.testing.assert_array_equal(ys, [0, .5, .75])


class NeighbourTests(unittest.TestCase):
    def test_valid_reproducible_batches_for_every_solver(self):
        for name in ("lingeling", "Spear-32_1.2.1", "cryptominisat", "glucose_static"):
            with self.subTest(name=name):
                solver = Solver(name, "runsolver", seed=73)
                for config in (solver.configspace.get_default_configuration(),
                               solver.configspace.sample_configuration()):
                    original = config.get_array().copy()
                    model = Mock()
                    model.predict.side_effect = lambda candidates: np.arange(len(candidates))
                    best = solver.sample_best_neighbour(config, model, rng=np.random.default_rng(8))
                    model.predict.assert_called_once()
                    batch = model.predict.call_args.args[0]
                    self.assertEqual(best, batch[-1])
                    for candidate in batch:
                        candidate.check_valid_configuration()
                        self.assertNotEqual(candidate, config)
                    np.testing.assert_array_equal(config.get_array(), original)
                    solver.sample_best_neighbour(config, model, rng=np.random.default_rng(8))
                    self.assertEqual(model.predict.call_args.args[0], batch)


@patch("builtins.print")
class ValidationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "validation_data.p"
        self.solver = Mock(spec=['name', 'run_capped'])
        self.solver.name = "test"
        self.solver.run_capped.return_value = (1, True)
        self.instances = ["a", "b"]
        self.state = {"i_stars": [2, 2, 3], "configs": {
            2: {"config": {"index": 4}}, 3: {"config": {"index": 7}},
        }}
        self.settings = dict(solver=self.solver, utility=(u_step, {"k0": 1}), seed=12)

    def test_instances_without_replacement(self, _):
        pool = list(range(300))
        sample = sample_instances(pool, 200, 12)
        self.assertEqual(len(set(sample)), 200)
        self.assertEqual(sample_instances(reversed(pool), 200, 12), sample)
        self.assertNotEqual(sample_instances(pool, 200, 13), sample)
        self.assertCountEqual(sample_instances(pool, 500, 12), pool)

    def test_cutoff_utility_and_one_score_per_incumbent(self, _):
        self.solver.run_capped.side_effect = [(1, True), (1, False), (1, False), (1, False)]
        scores = validate(self.state, self.instances, 1, self.path, **self.settings)
        self.assertEqual(scores, {2: 0.5, 3: 0.0})
        with self.path.open("rb") as file:
            self.assertEqual(pickle.load(file), scores)

    def test_restart_repeats_exactly_the_unfinished_incumbent(self, _):
        validate(self.state, self.instances, 1, self.path, **self.settings)
        uninterrupted = self.solver.run_capped.call_args_list.copy()
        self.solver.reset_mock()
        self.solver.run_capped.side_effect = [(1, True), (1, True), (1, True), KeyboardInterrupt]
        with self.assertRaises(KeyboardInterrupt):
            validate(self.state, self.instances, 1, self.path, overwrite=True, **self.settings)
        self.solver.run_capped.side_effect = None
        self.solver.reset_mock()
        scores = validate(self.state, self.instances, 1, self.path, **self.settings)
        self.assertEqual(self.solver.run_capped.call_args_list, uninterrupted[2:])
        self.assertEqual(scores, {2: 1, 3: 1})

    def test_reject_stale_scores(self, _):
        validate(self.state, self.instances, 1, self.path, **self.settings)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            validate(self.state, self.instances, 2, self.path, **self.settings)
        self.state["configs"][2]["config"]["index"] = 9
        with self.assertRaisesRegex(ValueError, "overwrite"):
            validate(self.state, self.instances, 1, self.path, **self.settings)
        self.assertEqual(self.solver.run_capped.call_count, 4)


if __name__ == "__main__":
    unittest.main()
