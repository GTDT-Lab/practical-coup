"""Exercise the two algorithms with repeatable (configuration, instance, seed) runtimes."""

import math
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ConfigSpace as CS
import numpy as np

from bounds import kl_lower, kl_upper, radius
from coup import COUP
from solver import Solver


class Synthetic:
    name = 'synthetic'

    def __init__(self, runtime=None):
        self.configspace = CS.ConfigurationSpace({'x': (1, 100)}, seed=43)
        self.runtime = runtime or (lambda config, instance, seed: (config['x'] + instance + seed) % 17 / 2)
        self.calls = []
        self.interrupt_at = None

    def run_capped(self, config, instance, seed, cap):
        if self.interrupt_at == len(self.calls):
            raise KeyboardInterrupt
        self.calls.append((config.config_id, instance, seed, cap))
        t = self.runtime(config, instance, seed)
        return min(t, cap), t <= cap


def utility(t):
    return 1 / max(t, 1)


def algorithm(solver=None, **kwargs):
    return COUP(solver or Synthetic(), range(43), utility,
                **dict(dict(seed=5528, n0=3, usemodel=False, utility_id='1/max(t,1)'), **kwargs))


def fixed(solver, n=2, **kwargs):
    configs = [CS.Configuration(solver.configspace, values={'x': x}) for x in range(1, n + 1)]
    return algorithm(solver, fixed_configs=configs, **kwargs)


class AlgorithmTests(unittest.TestCase):
    def test_initial_report_and_singleton(self):
        c = algorithm(n0=1)
        self.assertEqual(c.guarantee(), {'i_star': 0, 'epsilon': 0, 'gamma': 1})
        self.assertEqual(c.select(), [0])
        self.assertEqual(c.k[0], 1)
        for key in c._bounds:
            self.assertEqual(getattr(c, key)[0], int(key in ('U_hat_ucb', 'UCB')))
        s = fixed(Synthetic(), 1)
        self.assertEqual(s.optimize(), {'i_star': 0, 'epsilon': 0})
        self.assertEqual(s.solver.calls, [])
        self.assertFalse(s.step())

    def test_doubling_reuses_only_timeouts_and_replaces_old_utilities(self):
        # At cap 1 the old observation earns 1. At cap 2 it can either
        # complete, finish exactly at the cap, or time out again.
        for runtime in (1, 1.5, 2, 3):
            with self.subTest(runtime=runtime):
                s = Synthetic(lambda *_: runtime)
                c = fixed(s)
                c.step()
                c.step()
                self.assertEqual(c.m, {0: 1, 1: 1})
                self.assertEqual(c.F_hat[0], float(runtime == 1))
                self.assertEqual(c.U_hat[0], 1)
                self.assertEqual(c.k[0], 1)
                c.step()
                self.assertEqual(c.k[0], 2)
                self.assertEqual(c.m[0], 2)
                self.assertEqual(c.F_hat[0], float(runtime <= 2))
                self.assertEqual(c.U_hat[0], utility(min(runtime, 2)))
                self.assertEqual(len(c.configs[0]['completed']), 2 if runtime <= 2 else 0)
                self.assertEqual(len(s.calls), 3 if runtime == 1 else 4)
                if runtime > 1:
                    self.assertEqual(s.calls[0][:3], s.calls[2][:3])
                    self.assertEqual(s.calls[2][3], 2)
                self.assertEqual(c.total_cpu_time, sum(min(runtime, call[-1]) for call in s.calls))

    def test_recompute_all_observations_after_each_round(self):
        c = fixed(Synthetic(), 4)
        for _ in range(1000):
            before = c.m.copy()
            selected = c.select()
            self.assertEqual(len(selected), 1)
            self.assertEqual(c.UCB[selected[0]], max(c.UCB))
            c.step()
            for i, config in c.configs.items():
                self.assertEqual(c.m[i], before[i] + (i in selected))
                self.assertEqual(c.m[i], len(config['pairs']))
                if not c.m[i]:
                    continue
                true = [c.solver.runtime(config['config'], c.instances[j], seed)
                        for j, seed in config['pairs']]
                times = [min(t, c.k[i]) for t in true]
                completed = {j: t for j, t in enumerate(true) if t <= c.k[i]}
                self.assertEqual(config['runtimes'], dict(enumerate(times)))
                self.assertEqual(config['completed'], completed)
                mean = math.fsum(utility(t) for t in times) / len(times)
                fraction = len(completed) / len(times)
                self.assertAlmostEqual(c.U_hat[i], mean, places=14)
                self.assertEqual(c.F_hat[i], fraction)
                a = math.log(36 * c.n**2 * c.m[i]**2 * (1 + math.log2(c.k[i]))**2 / c.delta) / c.m[i]
                self.assertAlmostEqual(c.UCB[i], kl_upper(mean, a), places=12)
                self.assertAlmostEqual(c.LCB[i], kl_lower(mean, a)
                                       - utility(c.k[i]) * (1 - kl_lower(fraction, a)), places=12)
            self.assertEqual(c.LCB[c.i_star], max(c.LCB))
            self.assertEqual(c.epsilon_full, max([0] + [c.UCB[i] - max(c.LCB)
                                                       for i in range(c.n) if i != c.i_star]))
        self.assertGreaterEqual(max(c.k.values()), 4)
        self.assertEqual(c.rerun_conflicts, 0)

    def test_mixed_completion_and_timeout_at_equal_observed_time(self):
        c = fixed(Synthetic())
        i = 0
        c._apply(dict(i=i, cap=1, jobs=[0], observations=[((0, 1), 1, True)]))
        c._apply(dict(i=i, cap=1, jobs=[1], observations=[((0, 2), 1, False)]))
        self.assertEqual(c.F_hat[i], .5)
        self.assertEqual(c.configs[i]['completed'], {0: 1})
        self.assertEqual(c.configs[i]['runtimes'], {0: 1, 1: 1})
        self.assertEqual(c._plan(i)['jobs'], [1, 2])

    def test_random_count_and_parity_with_prescribed_and_repeat_draws(self):
        for n0 in (19, 20):
            s = Synthetic()
            start = s.configspace.get_default_configuration()
            with patch.object(COUP, '_random_config', return_value=start), \
                    patch.object(COUP, '_propose', return_value=start):
                c = algorithm(s, n0=n0, usemodel=True, start_config=start)
                self.assertEqual(c.configs[0]['source'], 'prescribed')
                self.assertEqual(c.n, n0 + 1)
                self.assertEqual(c.random_count, n0)
                self.assertTrue(all(c.is_from_random_sample[1:]))
                for added in range(1, 7):
                    c.add_new_config()
                    self.assertEqual(c.configs[c.n-1]['source'], 'model' if added % 2 else 'random')
                    r = n0 + added // 2
                    self.assertEqual(c.random_count, r)
                    self.assertAlmostEqual(c.gamma, math.log(math.pi**2 * r**2 / (.03)) / r)
                self.assertEqual([c.get_configuration(i).config_id for i in range(c.n)], list(range(c.n)))

    def test_select_distinct_maxima_and_compare_the_right_group(self):
        s = Synthetic()
        c = algorithm(s, start_config=s.configspace.get_default_configuration())
        c.U_hat[:] = [.7, .9, .3, .2]
        c.UCB[:] = [.95, .99, .8, .7]
        c.LCB[:] = [.85, .2, .1, 0]
        self.assertEqual(c.select(), [1, 2, 0])
        self.assertEqual(c.i_star, 0)
        self.assertAlmostEqual(c.epsilon_star, .14)
        c.LCB[1] = .87
        self.assertEqual(c.epsilon_star, 0)
        self.assertAlmostEqual(c.epsilon_full, .08)
        c.U_hat[0] = 1
        self.assertEqual(c.select(), [0, 1])

    def test_n_increase_recomputes_current_bounds_without_intersections(self):
        c = algorithm(Synthetic(lambda *_: .5), n0=3)
        c.step()
        n = c.n
        old_mean = c.U_hat.copy()
        old_lcb = c.LCB.copy()
        c.add_new_config()
        np.testing.assert_array_equal(c.U_hat[:n], old_mean)
        self.assertLess(c.LCB[0], old_lcb[0])
        a = radius(n + 1, 1, 1, c.delta)
        self.assertAlmostEqual(c.LCB[0], 2 * math.exp(-a) - 1)
        self.assertEqual((c.LCB[-1], c.UCB[-1]), (0, 1))

    def test_model_draw_has_fresh_stream_and_cannot_shift_random_draws(self):
        def propose(optimizer):
            # Deliberately depend on training observations and consume many
            # candidates. Neither action may reuse or shift evaluation data.
            self.assertTrue(optimizer.configs[0]['pairs'])
            optimizer.solver.configspace.sample_configuration(size=300)
            return optimizer.get_configuration(0)

        with patch.object(COUP, '_propose', propose):
            c = algorithm(n0=1, usemodel=True)
            c.step()
            self.assertEqual(c.configs[1]['source'], 'model')
            c.step()
            self.assertEqual(c.configs[2]['source'], 'random')
            self.assertEqual(c.configs[0]['config'], c.configs[1]['config'])
            self.assertEqual(c.get_configuration(2), algorithm(n0=2).get_configuration(1))
            self.assertEqual(c.configs[1]['pairs'][0], c._pair(1, 0))
            self.assertNotEqual(c.configs[1]['pairs'][0], c.configs[0]['pairs'][0])
            self.assertEqual(c.random_counts, [1, 1, 1])
            self.assertEqual(c.random_count, 2)
        # Replacement is essential, even with only one possible pair.
        same = COUP(Synthetic(), [5], utility, maxseed=1, n0=2, usemodel=False)
        same.step()
        self.assertEqual(same.configs[0]['pairs'], same.configs[1]['pairs'])

    def test_last_report_is_not_best_historical_epsilon(self):
        c = algorithm(n0=1)
        c.optimize(max_rounds=5)
        self.assertEqual(c.epsilon_stars[0], 0)
        self.assertGreater(c.epsilon_stars[-1], 0)
        self.assertEqual(c.guarantee()['epsilon'], c.epsilon_stars[-1])
        self.assertEqual(len(c.i_stars), c.r + 1)

    def test_flags_observable_violation_of_fixed_runtime_assumption(self):
        c = fixed(Synthetic(lambda *_: 3))
        c.step()
        c.step()
        c.solver.runtime = lambda *_: .75
        with self.assertWarnsRegex(RuntimeWarning, "Inconsistent rerun"):
            c.step()
        self.assertEqual(c.rerun_conflicts, 1)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'training_data.p'

    def checkpoint(self):
        with self.path.open('rb') as file:
            return pickle.load(file)

    def assert_same(self, a, b):
        # Physical wall time is not reproducible, logical solver CPU time is.
        for field in a._fields:
            if field == 'observation_times_wallclock':
                continue
            x, y = getattr(a, field), getattr(b, field)
            if field in a._bounds:
                np.testing.assert_array_equal(x, y)
            else:
                self.assertEqual(x, y, field)
        self.assertEqual(a.select(), b.select())
        self.assertEqual(a.guarantee(), b.guarantee())

    def test_budget_during_doubling_then_resume_before_next_sample(self):
        s = Synthetic(lambda *_: 1.5)
        c = fixed(s, savepath=self.path)
        last = c.optimize(max_cpu_time=3.5)
        self.assertEqual(c.r, 2)
        self.assertEqual(c.total_cpu_time, 3.5)
        self.assertEqual(c.m[0], 1)
        self.assertEqual(len(c.pending[0]['observations']), 1)
        self.assertEqual(last, c.guarantee())
        resumed = fixed(s, state=self.checkpoint())
        resumed.optimize(max_rounds=30)
        full = fixed(Synthetic(lambda *_: 1.5))
        full.optimize(max_rounds=30)
        self.assert_same(resumed, full)
        self.assertEqual(s.calls, full.solver.calls)

    def test_interrupted_mid_round_returns_last_report_without_reselection(self):
        s = Synthetic()
        s.interrupt_at = 1
        c = algorithm(s, savepath=self.path)
        first_report = c.guarantee()
        self.assertEqual(c.optimize(max_rounds=12), first_report)
        self.assertEqual(len(c.i_stars), 1)
        self.assertEqual(sum(c.m.values()), 1)
        s.interrupt_at = None
        resumed = algorithm(s, state=self.checkpoint())
        resumed.optimize(max_rounds=12)
        full = algorithm()
        full.optimize(max_rounds=12)
        self.assert_same(full, resumed)
        self.assertEqual(full.solver.calls, s.calls)

    def test_failed_solver_call_checkpoints_without_inventing_an_observation(self):
        c = algorithm(savepath=self.path)
        with patch.object(c.solver, 'run_capped', side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                c.optimize(max_rounds=1)
        snapshot = self.checkpoint()
        self.assertEqual(snapshot['pending'][0]['observations'], [])
        resumed = algorithm(state=snapshot)
        resumed.step()
        fresh = algorithm()
        fresh.step()
        self.assert_same(fresh, resumed)

    def test_interrupt_training_keeps_the_report_and_pending_addition(self):
        c = algorithm(n0=1, usemodel=True, savepath=self.path)
        with patch.object(COUP, '_propose', side_effect=KeyboardInterrupt):
            c.optimize(max_rounds=2)
        self.assertTrue(c.add_pending)
        self.assertEqual(c.r, 1)
        self.assertEqual(len(c.i_stars), 2)
        resumed = algorithm(n0=1, usemodel=True, state=self.checkpoint())
        full = algorithm(n0=1, usemodel=True)
        with patch.object(COUP, '_propose', return_value=c.get_configuration(0)):
            resumed.optimize(max_rounds=2)
            full.optimize(max_rounds=2)
        self.assert_same(full, resumed)

    def test_periodic_save_is_after_addition_and_snapshot_is_reusable(self):
        c = algorithm(n0=1)
        snapshots = []
        with patch.object(c, 'save_state', side_effect=lambda: snapshots.append(c.get_state())):
            c.optimize(max_rounds=10, savemod=1)
        checkpoint = snapshots[0]
        self.assertEqual(checkpoint['r'], 1)
        self.assertEqual(checkpoint['n'], 2)
        self.assertEqual(checkpoint['random_counts'], [1, 1])
        self.assertFalse(checkpoint['add_pending'])
        for _ in range(2):
            resumed = algorithm(n0=1, state=checkpoint)
            resumed.optimize(max_rounds=10)
            self.assert_same(c, resumed)
        self.assertEqual(checkpoint['m'], {0: 1, 1: 0})

    def test_old_or_mismatched_checkpoint_rejected(self):
        with self.assertRaisesRegex(ValueError, "Legacy"):
            algorithm(state={'r': 8})
        with self.assertRaisesRegex(ValueError, "Legacy"):
            algorithm(state={'version': 2})
        snapshot = algorithm().get_state()
        for kwargs in (dict(n0=8), dict(seed=33), dict(delta=.5), dict(utility_id='other')):
            with self.assertRaisesRegex(ValueError, 'settings'):
                algorithm(state=snapshot, **kwargs)
        with self.assertRaisesRegex(ValueError, "k0"):
            algorithm(k0=2)

    def test_unnamed_utilities_cannot_mix_old_and_new_observations(self):
        solver = Synthetic(lambda *_: .5)
        original = COUP(solver, [1], lambda t: max(0, 1-t), n0=2, usemodel=False,
                        utility_id='uniform-1')
        original.step()
        for settings in ({}, {'utility_id': 'uniform-0.5'}):
            with self.assertRaisesRegex(ValueError, 'utility_id|settings'):
                COUP(solver, [1], lambda t: max(0, 1-2*t), n0=2, usemodel=False,
                     state=original.get_state(), **settings)
        with self.assertRaisesRegex(ValueError, "utility_id"):
            COUP(solver, [1], utility, savepath=self.path)
        with self.assertRaisesRegex(ValueError, "utility_id"):
            COUP(solver, [1], utility, n0=1).get_state()

    def test_full_model_and_random_streams_across_restart(self):
        # Exercise the production XGBoost defaults, candidate pool and
        # ConfigSpace interface. Only the physical SAT solver is replaced.
        def make(**kwargs):
            solver = Solver('lingeling', 'unused', seed=73)
            solver.run_capped = lambda *args: (.25, True)
            solver.input_identity = lambda instances: 'fixed synthetic observations'
            return COUP(solver, range(11), lambda t: 0., n0=1, seed=73,
                        utility_id='zero', **kwargs)

        c = make(savepath=self.path)
        c.optimize(max_rounds=2, savemod=1)
        resumed = make(state=self.checkpoint())
        resumed.optimize(max_rounds=4)
        full = make()
        full.optimize(max_rounds=4)
        self.assert_same(resumed, full)
        self.assertEqual(resumed.random_counts, [1, 1, 1, 2, 2])
        self.assertEqual([record['source'] for record in resumed.configs.values()],
                         ['random', 'model', 'random', 'model', 'random'])


if __name__ == '__main__':
    unittest.main()
