import os
import time
import pickle
import numpy as np

from configuration_tester import ConfigurationTester


class SPC:
    """Structure Procrastination with Confidence (SPC).

    Graham et al. "Procrastinating with Confidence: Near-Optimal,
    Anytime, Adaptive Algorithm Configuration".

    At each iteration, the configuration with the lowest lower confidence
    bound (LCB) on expected runtime is selected and run on the next
    instance in its procrastination queue. Configs that time out are
    re-queued with a larger captime (theta_multiplier * theta). The
    incumbent is always the config that has handled the most instances.

    Parameters
    ----------
    solver            : Solver object (provides configspace and dorun)
    instances         : list of instance file paths
    n0                : number of configurations to sample initially
    k0                : initial captime for each configuration
    theta_multiplier  : captime growth factor on timeout (default 2)
    start_config      : optional configuration to use as the first config
    state             : optional saved state dict for resuming
    savepath          : path for pickling state
    maxseed           : upper bound for random seeds
    """

    def __init__(self, solver, instances, n0=50, k0=1, theta_multiplier=2,
                 start_config=None, state={}, savepath=None, maxseed=int(1e8)):
        self.solver = solver
        self.instances = instances
        self.n0 = n0
        self.k0 = k0
        self.theta_multiplier = theta_multiplier
        self.start_config = start_config
        self.savepath = savepath
        self.maxseed = int(maxseed)

        self.init_state(state)

        if len(state) == 0:
            for _ in range(self.n0):
                self._add_config()

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def init_state(self, state):
        self.configs = state.get('configs', {})      # id -> {'config', 'tester', 'runtimes', 'completed'}
        self.n = state.get('n', 0)
        self.instance_map = state.get('instance_map', {})  # instance_id -> (path, seed)

        self.total_cpu_time = state.get('total_cpu_time', 0)
        self._wallclock_time = state.get('wallclock_time', 0)
        self.iter_count = state.get('iter_count', 0)

        self.i_stars = state.get('i_stars', [])
        self.observation_times_cpu = state.get('observation_times_cpu', [])
        self.observation_times_wallclock = state.get('observation_times_wallclock', [])

        self.t0 = time.time()

    def get_state(self):
        return {
            'configs': self.configs,
            'n': self.n,
            'instance_map': self.instance_map,
            'total_cpu_time': self.total_cpu_time,
            'wallclock_time': self._wallclock_time,
            'iter_count': self.iter_count,
            'i_stars': self.i_stars,
            'observation_times_cpu': self.observation_times_cpu,
            'observation_times_wallclock': self.observation_times_wallclock,
        }

    def save_state(self):
        with open(self.savepath + '.tmp', 'wb') as f:
            pickle.dump(self.get_state(), f)
        os.replace(self.savepath + '.tmp', self.savepath)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _add_config(self):
        """Sample a new configuration and create its tester."""
        if self.n == 0 and self.start_config is not None:
            config = self.start_config
            print(f"SPC adding start_config (i=0) ...")
        elif self.n == 0:
            config = self.solver.configspace.get_default_configuration()
            print(f"SPC adding default config (i=0) ...")
        else:
            config = self.solver.configspace.sample_configuration()

        tester = ConfigurationTester(self.n, self.k0, self.theta_multiplier)
        self.configs[self.n] = {
            'config': config,
            'tester': tester,
            'runtimes': {},
            'completed': {},
        }
        self.n += 1

    def _get_or_create_instance(self, instance_id):
        """Return the (instance_path, seed) for a given integer instance_id,
        sampling a fresh one if it hasn't been seen before."""
        if instance_id not in self.instance_map:
            if self.solver.name == 'synthetic':
                self.instance_map[instance_id] = ('', 0)
            else:
                path = self.instances[np.random.randint(len(self.instances))]
                seed = np.random.randint(0, self.maxseed)
                self.instance_map[instance_id] = (path, seed)
        return self.instance_map[instance_id]

    def _run(self, config_id, instance_id, captime):
        """Run config_id on instance_id with the given captime."""
        config = self.configs[config_id]['config']
        path, seed = self._get_or_create_instance(instance_id)
        t = self.solver.dorun(config, path, seed, captime)

        run_idx = len(self.configs[config_id]['runtimes'])
        self.configs[config_id]['runtimes'][run_idx] = t
        if t < captime:
            self.configs[config_id]['completed'][run_idx] = t

        self.total_cpu_time += t
        return t

    def _incumbent(self):
        """Config with the highest number of active instances."""
        return max(self.configs, key=lambda i: self.configs[i]['tester'].get_num_active())

    def _record_observation(self):
        self.i_stars.append(self._incumbent())
        self.observation_times_cpu.append(self.total_cpu_time)
        self.observation_times_wallclock.append(self.wallclock_time)

    # ------------------------------------------------------------------
    # Main optimization loop
    # ------------------------------------------------------------------

    def optimize(self, max_cpu_time=float('inf'), max_wallclock_time=float('inf'),
                 savemod=50, printmod=50):
        """SPC main loop."""

        self._record_observation()

        try:
            while (self.total_cpu_time < max_cpu_time
                   and self.wallclock_time < max_wallclock_time):

                # Select the config with the lowest LCB
                i = min(self.configs,
                        key=lambda cid: self.configs[cid]['tester'].get_confidence_bound(self.iter_count))

                # Run one step for that config
                tester = self.configs[i]['tester']
                tester.execute_step(
                    lambda instance_id, captime: self._run(i, instance_id, captime),
                    self.iter_count,
                )

                self._record_observation()

                if self.iter_count % savemod == 0:
                    self.save_state()

                if self.iter_count % printmod == 0:
                    print(self.message())

                self.iter_count += 1

        except KeyboardInterrupt:
            print(f"\nSPC received KeyboardInterrupt. Saving state.\n")
            self.save_state()
            print(self.message())
            return

        print(f"\nSPC reached budget.", flush=True)
        self.save_state()
        print(self.message())

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def message(self):
        i_star = self._incumbent()
        num_actives = [self.configs[i]['tester'].get_num_active() for i in self.configs]
        captimes = [self.configs[i]['tester'].get_captime() for i in self.configs]
        return (f"SPC: iter={self.iter_count}, n={self.n}, "
                f"i_star={i_star}, "
                f"num_active=[{min(num_actives)}, {max(num_actives)}], "
                f"num_active[i_star]=[{self.configs[i_star]['tester'].get_num_active()}], "
                f"captime=[{min(captimes)}, {max(captimes)}], "
                f"total_cpu_time={self.total_cpu_time:.1f}")

    def guarantee(self):
        i_star = self._incumbent()
        return {
            'i_star': i_star,
            'num_active': self.configs[i_star]['tester'].get_num_active(),
        }

    def get_configuration(self, config_id):
        return self.configs[config_id]['config']

    @property
    def wallclock_time(self):
        t1 = time.time()
        self._wallclock_time += (t1 - self.t0)
        self.t0 = t1
        return self._wallclock_time
