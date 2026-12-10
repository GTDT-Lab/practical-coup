import os
import math
import time
import pickle
import numpy as np


class ACBand:
    """AC-Band: A Combinatorial Bandit-Based Approach to Algorithm Configuration.

    Brandt et al., AAAI 2023. Proceeds in E epochs. Each epoch calls CSE
    (Combinatorial Successive Elimination) on n_e configurations with
    elimination aggressiveness rho_e. Both n_e and rho_e decrease with e,
    so later epochs are smaller and more conservative. The best configuration
    from each epoch is carried into the next as the incumbent.

    Parameters
    ----------
    solver       : Solver object (provides configspace and dorun)
    instances    : list of instance file paths
    u            : utility function u(runtime) -> [0, 1]
    k            : group size for CSE (paper recommends k=2)
    alpha        : proportion of epsilon-best configs in the config space
    delta        : failure probability
    B            : total instance budget (approx. total solver calls)
    captime      : per-run time cap in seconds
    n0           : reference set size; must be > N_{alpha,delta};
                   defaults to N_{alpha,delta} + 1
    start_config : optional starting config used as first epoch's incumbent
    state        : optional saved state dict for resuming
    savepath     : path for pickling state
    maxseed      : upper bound for random seeds
    """

    def __init__(self, solver, instances, u, k=2, alpha=0.01, delta=0.05, B=1000,
                 captime=300, n0=None, start_config=None,
                 state={}, savepath=None, maxseed=int(1e8)):
        self.solver = solver
        self.instances = instances
        self.u = u
        self.k = k
        self.alpha = alpha
        self.delta = delta
        self.B = B
        self.captime = captime
        self.start_config = start_config
        self.savepath = savepath
        self.maxseed = int(maxseed)

        # Derived parameters (following reference implementation)
        N = math.ceil(math.log2(delta) / math.log2(1.0 - alpha))
        self.N = N
        self.n0 = (N + 1) if n0 is None else n0
        assert self.n0 > N, f"n0 ({self.n0}) must be > N_alpha_delta ({N})"

        self.E = math.ceil(math.log2(self.n0 / (self.n0 - N)))
        q = 1.0 + (k - 1) / self.E
        self.C1 = math.log(2, q)
        self.C2 = 1.0 + math.log(self.n0 + 4 * self.n0 / (self.n0 - N), q)
        self.C3 = math.log(k, q)

        self.init_state(state)

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def init_state(self, state):
        self.total_cpu_time = state.get('total_cpu_time', 0)
        self._wallclock_time = state.get('wallclock_time', 0)

        self.configs = state.get('configs', {})
        self.n_configs = state.get('n_configs', 0)
        self.n_total_runs = state.get('n_total_runs', 0)

        self.incumbent_id = state.get('incumbent_id', None)
        self.incumbent_utility = state.get('incumbent_utility', -np.inf)

        self.epoch = state.get('epoch', 0)  # 0 = not yet started

        self.t0 = time.time()

    def get_state(self):
        return {
            'total_cpu_time': self.total_cpu_time,
            'wallclock_time': self._wallclock_time,
            'configs': self.configs,
            'n_configs': self.n_configs,
            'n_total_runs': self.n_total_runs,
            'incumbent_id': self.incumbent_id,
            'incumbent_utility': self.incumbent_utility,
            'epoch': self.epoch,
        }

    def save_state(self):
        with open(self.savepath + '.tmp', 'wb') as f:
            pickle.dump(self.get_state(), f)
        os.replace(self.savepath + '.tmp', self.savepath)

    # ------------------------------------------------------------------
    # Budget formula helpers (following reference compute_parameter.py)
    # ------------------------------------------------------------------

    def _c_e(self, e):
        """Epoch budget scaling factor; I_e = B / c_e."""
        num = (self.C1 * self.E - (2**self.E - 1) * (2*self.C1 - self.C2 - self.C3)) * 2**e
        den = 2**self.E * (-e * self.C1 + self.C2 + self.C3)
        return num / den

    # ------------------------------------------------------------------
    # CSE helpers
    # ------------------------------------------------------------------

    def _f_rho(self, x, rho):
        """Number of arms to keep from a group of x with aggressiveness rho."""
        return math.floor(x / (2**rho))

    def _g(self, x, rho):
        """Active configs surviving one phase-1 CSE round with x configs."""
        f = max(self._f_rho(self.k, rho), 1)
        return f * math.floor(x / self.k) + (x % self.k)

    def _compute_R(self, rho, n):
        """Total CSE rounds for n initial configs with aggressiveness rho."""
        # Phase-1 rounds: iterate g until active set drops below k
        if n >= self.k:
            r1, gx = 1, self._g(n, rho)
            while gx > self.k:
                gx = self._g(gx, rho)
                r1 += 1
            last = gx
        else:
            r1, last = 0, n

        # Phase-2 rounds: iterate f_rho until 1 survivor
        if last > 1:
            r2, fx = 1, self._f_rho(last, rho)
            while fx > 1:
                fx = self._f_rho(fx, rho)
                r2 += 1
        else:
            r2 = 0

        return r1 + r2

    # ------------------------------------------------------------------
    # Internal run helpers
    # ------------------------------------------------------------------

    def _add_config(self, config):
        cid = self.n_configs
        self.configs[cid] = {'config': config, 'runtimes': {}, 'completed': {}}
        self.n_configs += 1
        return cid

    def _run(self, config_id):
        """Run config_id once on a fresh random (instance, seed) pair."""
        config = self.configs[config_id]['config']
        if self.solver.name == 'synthetic':
            instance = ''
        else:
            instance = self.instances[np.random.randint(len(self.instances))]
        seed = np.random.randint(0, self.maxseed)
        t = self.solver.dorun(config, instance, seed, self.captime)

        run_idx = len(self.configs[config_id]['runtimes'])
        self.configs[config_id]['runtimes'][run_idx] = t
        if t < self.captime:
            self.configs[config_id]['completed'][run_idx] = t

        self.total_cpu_time += t
        self.n_total_runs += 1
        return t

    # ------------------------------------------------------------------
    # CSE subroutine
    # ------------------------------------------------------------------

    def _arm_elimination(self, config_ids, b, num_winners, max_cpu_time, max_wallclock_time):
        """Run each config on b fresh instances; return top num_winners by mean utility.

        Returns (ranked_config_ids, budget_exhausted).
        """
        b = max(1, b)
        utilities = {}
        for cid in config_ids:
            runs = []
            for _ in range(b):
                if (self.total_cpu_time >= max_cpu_time
                        or self.wallclock_time >= max_wallclock_time):
                    utilities[cid] = np.mean(runs) if runs else -np.inf
                    for c in config_ids:
                        if c not in utilities:
                            utilities[c] = -np.inf
                    ranked = sorted(config_ids, key=lambda c: utilities[c], reverse=True)
                    return ranked[:max(1, num_winners)], True
                runs.append(self.u(self._run(cid)))
            utilities[cid] = np.mean(runs)

        ranked = sorted(config_ids, key=lambda c: utilities[c], reverse=True)
        return ranked[:max(1, num_winners)], False


    def _cse(self, config_ids, budget, rho, max_cpu_time, max_wallclock_time):
        """Combinatorial Successive Elimination.

        Parameters
        ----------
        config_ids : list of config IDs
        budget     : instance budget for this CSE call (approx. total solver calls)
        rho        : elimination aggressiveness in (0, log2(k)]

        Returns (winner_id, budget_exhausted).
        """
        n = len(config_ids)
        R = max(1, self._compute_R(rho, n))
        active = list(config_ids)

        # Phase 1: partition into groups of k and eliminate
        while len(active) >= self.k:
            print(f"CSE phase 1, len(active)={len(active)}, self.k={self.k}")
            groups = [active[i:i + self.k] for i in range(0, len(active), self.k)]

            remainder = []
            if len(groups[-1]) < self.k:
                remainder = groups[-1]
                groups = groups[:-1]

            if not groups:
                active = remainder
                break

            p = len(groups)
            b = max(1, math.floor(budget / (self.k * p * R)))
            f = max(1, self._f_rho(self.k, rho))

            next_active = list(remainder)
            for group in groups:
                winners, exhausted = self._arm_elimination(group, b, f, max_cpu_time, max_wallclock_time)
                next_active += winners
                if exhausted:
                    return next_active[0], True
            active = next_active

        # Phase 2: reduce until 1 survivor
        while len(active) > 1:
            print(f"CSE phase 1, len(active)={len(active)}")
            b = max(1, math.floor(budget / (len(active) * R)))
            f = max(1, self._f_rho(len(active), rho))
            active, exhausted = self._arm_elimination(active, b, f, max_cpu_time, max_wallclock_time)
            if exhausted:
                return active[0], True

        return active[0], False

    # ------------------------------------------------------------------
    # Main optimization
    # ------------------------------------------------------------------

    def optimize(self, max_cpu_time=float('inf'), max_wallclock_time=float('inf')):
        """Run AC-Band for E epochs."""

        print(f"\nAC-Band: E={self.E}, k={self.k}, n0={self.n0}, N={self.N}, B={self.B}",
              flush=True)

        try:
            # Initialise incumbent if not resuming
            if self.epoch == 0:
                if self.start_config is not None:
                    print(f"  Using start_config as initial incumbent.", flush=True)
                    cid = self._add_config(self.start_config)
                else:
                    cid = self._add_config(self.solver.configspace.sample_configuration())
                self.incumbent_id = cid

            for e in range(self.epoch + 1, self.E + 1):
                if (self.total_cpu_time >= max_cpu_time
                        or self.wallclock_time >= max_wallclock_time):
                    print(f"\nAC-Band reached budget before epoch {e}.", flush=True)
                    break

                n_e = math.ceil(self.n0 / (2**e)) + 1
                rho_e = math.log2((e + self.k - 1) / e)
                I_e = max(1, math.floor(self.B / self._c_e(e)))

                print(f"  Epoch {e}/{self.E}: n_e={n_e}, rho_e={rho_e:.3f}, I_e={I_e}",
                      flush=True)

                # Sample n_e - 1 fresh configs; carry forward current incumbent
                new_ids = [self._add_config(self.solver.configspace.sample_configuration()) for _ in range(n_e - 1)]
                all_ids = new_ids + [self.incumbent_id]

                # Run CSE
                winner_id, exhausted = self._cse(all_ids, I_e, rho_e, max_cpu_time, max_wallclock_time)

                # Update incumbent
                completed = self.configs[winner_id]['completed']
                utility = (np.mean([self.u(t) for t in completed.values()]) if completed else -np.inf)
                self.incumbent_id = winner_id
                self.incumbent_utility = utility

                self.epoch = e
                self.save_state()

                print(f"    Epoch {e} winner: id={self.incumbent_id}, "
                      f"utility={self.incumbent_utility:.4f}, "
                      f"total_cpu_time={self.total_cpu_time:.1f}", flush=True)

                if exhausted:
                    print(f"\nAC-Band reached budget mid-epoch {e}.", flush=True)
                    break

        except KeyboardInterrupt:
            print(f"\nAC-Band received KeyboardInterrupt. Saving state.\n")
            self.save_state()
            print(self.message())
            return

        print(f"\nAC-Band finished.", flush=True)
        self.save_state()
        print(self.message())

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def message(self):
        out = (f"AC-Band: E={self.E}, k={self.k}, epoch={self.epoch}/{self.E}, "
               f"n_configs={self.n_configs}, n_runs={self.n_total_runs}, "
               f"total_cpu_time={self.total_cpu_time:.1f}")
        if self.incumbent_id is not None:
            out += (f", incumbent_id={self.incumbent_id}, "
                    f"incumbent_utility={self.incumbent_utility:.4f}")
        return out

    def guarantee(self):
        return {
            'i_star': self.incumbent_id,
            'utility': self.incumbent_utility,
        }

    def get_configuration(self, config_id):
        return self.configs[config_id]['config']

    @property
    def wallclock_time(self):
        t1 = time.time()
        self._wallclock_time += (t1 - self.t0)
        self.t0 = t1
        return self._wallclock_time
