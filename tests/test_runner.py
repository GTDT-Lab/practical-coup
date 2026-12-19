"""Exercise CLI argument handling, durable training state, and validation together."""

import os
import pickle
import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import coup_runner
from solver import Solver


@patch('builtins.print')
class RunnerTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(root.name)
        pool = Path('sample')
        pool.mkdir()
        for i in range(4):
            (pool / f'{i}.cnf').touch()
        self.run_dir = Path('data/trial')
        Path('bin').mkdir()
        Path('bin/lingeling').write_bytes(b'solver-v1')
        Path('bin/runsolver').write_bytes(b'timer-v1')
        self.args = ['bin/lingeling', 'sample', '--runsolver=bin/runsolver',
                     '--runid=trial', '--no-model', '--n0=2',
                     '--seed=98', '--u=u_step k0=1', '--max_cpu_time=2']

    def load(self, name='training_data.p'):
        with (self.run_dir / name).open('rb') as file:
            return pickle.load(file)

    def test_training_resume_and_validation_share_only_the_instance_pool(self, _):
        with patch('solver.subprocess.run') as command:
            command.return_value.stdout = b"s SATISFIABLE\nCPU time (s): 1\n"
            report = coup_runner.main(self.args)
            state = self.load()
            self.assertEqual(state['is_from_random_sample'], [False, True, True])
            self.assertEqual(state['random_counts'], [2, 2])
            self.assertEqual(report['i_star'], state['i_stars'][-1])
            self.assertEqual(state['F_hat'][0], 1)
            self.assertEqual(state['U_hat'][0], 1)
            self.assertEqual(command.call_count, 2)
            coup_runner.main(self.args)
            self.assertEqual(command.call_count, 2)
            coup_runner.main([*self.args[:-1], '--max_cpu_time=4'])
            self.assertEqual(self.load()['total_cpu_time'], 4)
            training = (self.run_dir / 'training_data.p').read_bytes()
            training_seeds = {c.args[0][-2] for c in command.call_args_list}
            command.reset_mock()
            with patch('sys.argv', ['validate.py', 'trial', '--seed=98', '--captime=1']):
                runpy.run_module('validate', run_name='__main__')
            scores = self.load('validation_data.p')
            self.assertEqual(set(scores), set(self.load()['i_stars']))
            self.assertEqual(set(scores.values()), {1.0})
            self.assertEqual(command.call_count, len(scores) * 4)
            validation_seeds = {c.args[0][-2] for c in command.call_args_list}
            self.assertTrue(training_seeds.isdisjoint(validation_seeds))
            self.assertEqual((self.run_dir / 'training_data.p').read_bytes(), training)

    def test_random_only_start_and_incompatible_resume(self, _):
        args = [*self.args[:-1], '--dont_use_default_config', '--max_cpu_time=0']
        coup_runner.main(args)
        self.assertEqual(self.load()['is_from_random_sample'], [True, True])
        self.assertEqual(self.load()['r'], 0)
        for changed in (['--u=u_step k0=2'], ['--seed=99'], ['--n0=4']):
            with self.assertRaisesRegex(ValueError, 'settings'):
                coup_runner.main(args + changed)
        self.assertEqual(self.load('args.p').seed, 98)
        self.assertEqual(self.load()['r'], 0)

    def test_loaded_start_is_extra_and_does_not_shift_random_draws(self, _):
        config = Solver('lingeling', 'unused', seed=3).configspace.sample_configuration()
        with open("start.p", "wb") as file:
            pickle.dump({('lingeling', 'sample'): config}, file)
        args = [*self.args[:-1], '--max_cpu_time=0']
        coup_runner.main(args + ['--load_start_config_from_file=start.p'])
        records = self.load()['configs']
        self.assertEqual(records[0]['config'], config)
        self.assertEqual(records[0]['source'], 'prescribed')
        coup_runner.main(args + ['--dont_use_default_config', '--overwrite'])
        random = self.load()['configs']
        self.assertEqual([records[i+1]['config'] for i in range(2)],
                         [random[i]['config'] for i in range(2)])

    def test_resume_and_validation_reject_changed_files_with_identical_names(self, _):
        args = [*self.args[:-1], '--max_cpu_time=0']
        coup_runner.main(args)
        with patch('sys.argv', ['validate.py', 'trial', '--max_num_instances=1']), \
                patch.object(Solver, 'run_capped', return_value=(.25, True)) as run:
            runpy.run_module('validate', run_name='__main__')
            self.assertEqual(run.call_count, 1)
            selected = self.load('validation_data.p.settings')[0]['instances']
            unselected = next(p for p in Path('sample').glob('*.cnf') if str(p) not in selected)
            originals = {file: file.read_bytes() for file in self.run_dir.iterdir()}
            for path in [Path('bin/lingeling'), Path('bin/runsolver'), unselected]:
                with self.subTest(path=path):
                    contents = path.read_bytes()
                    path.write_bytes(b'changed')
                    with self.assertRaisesRegex(ValueError, 'settings'):
                        coup_runner.main(args)
                    with self.assertRaisesRegex(ValueError, 'training settings'):
                        runpy.run_module('validate', run_name='__main__')
                    path.write_bytes(contents)
            Path('sample/extra.cnf').touch()
            with self.assertRaisesRegex(ValueError, 'training settings'):
                runpy.run_module('validate', run_name='__main__')
            self.assertEqual(run.call_count, 1)
            self.assertEqual(originals, {p: p.read_bytes() for p in self.run_dir.iterdir()})

    def test_resume_compares_executable_contents_across_paths(self, _):
        args = [*self.args[:-1], '--max_cpu_time=0']
        coup_runner.main(args)
        Path('other').mkdir()
        other = Path('other/lingeling')
        other.write_bytes(b'solver-v2')
        with self.assertRaisesRegex(ValueError, 'settings'):
            coup_runner.main([str(other), *args[1:]])
        other.write_bytes(Path('bin/lingeling').read_bytes())
        coup_runner.main([str(other), *args[1:]])

    def test_ctrl_c_while_waiting_for_solver(self, _):
        def stop(*args, **kwargs):
            handler = coup_runner.signal.getsignal(coup_runner.signal.SIGINT)
            handler(coup_runner.signal.SIGINT, None)
            raise subprocess.CalledProcessError(1, "runsolver")
        with patch('solver.subprocess.run', side_effect=stop):
            result = coup_runner.main(self.args)
        self.assertEqual(result, {'i_star': 0, 'epsilon': 1, 'gamma': 1})
        self.assertEqual(self.load()['pending'][0]['observations'], [])
        self.assertEqual(self.load()['r'], 0)
        with patch.object(Solver, 'run_capped', return_value=(1, False)):
            coup_runner.main(self.args)
        self.assertEqual(self.load()['r'], 1)


if __name__ == '__main__':
    unittest.main()
