import os
import sys
import argparse
import pickle
import numpy as np

from solver import Solver
from acband import ACBand
from utils import parse_u, u_to_str, ensure_directory


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    ## experimental setup
    parser.add_argument("solver", help="path to solver")
    parser.add_argument("instancedir", help="path to instance directory")
    parser.add_argument('--runid', help="a string to help identify the run", type=str)
    parser.add_argument('--u', help="utility function", nargs='?', default="u_pareto k0=.01 a=1", type=parse_u)
    parser.add_argument('--seed', help="random seed", nargs='?', default=98, type=int)
    parser.add_argument('--runsolver', help="path to runsolver", default="../runsolver/runsolverx64/runsolver", type=str)
    parser.add_argument('--overwrite', help="overwrite existing data for this run", action='store_true')
    parser.add_argument('--dont_use_default_config', help="start with a random config instead of the solver's default", action='store_true')
    parser.add_argument('--load_start_config_from_file', help="load the starting configuration from a given file path", nargs='?', default=None, type=str)

    ## acband parameters
    parser.add_argument('--k', help="group size for CSE (paper recommends k=2)", nargs='?', default=2, type=int)
    parser.add_argument('--alpha', help="proportion of epsilon-best configs in the config space", nargs='?', default=0.01, type=float)
    parser.add_argument('--delta', help="failure probability", nargs='?', default=0.01, type=float)
    parser.add_argument('--B', help="total instance budget (approx. total solver calls)", nargs='?', default=1000, type=int)
    parser.add_argument('--captime', help="per-run time cap in seconds", nargs='?', default=30, type=float)
    parser.add_argument('--n0', help="reference set size (default: N_alpha_delta + 1)", nargs='?', default=None, type=int)
    parser.add_argument('--max_wallclock_time', help="max wallclock time, seconds", nargs='?', default=1e10, type=float)
    parser.add_argument('--max_cpu_time', help="max cpu time, seconds", nargs='?', default=1e10, type=float)

    args = parser.parse_args()

    u_fn, u_params = args.u
    u_str = u_to_str(args.u)

    solver = Solver(args.solver, args.runsolver, seed=args.seed)

    instances = [os.path.join(args.instancedir, f) for f in os.listdir(args.instancedir) if f.endswith('.cnf')]
    instances.sort()
    np.random.seed(args.seed)
    np.random.shuffle(instances)

    solver_name = args.solver.split('/')[-1]
    instance_name = args.instancedir.split('/')[-2]

    ensure_directory(f"data/{args.runid}")
    state_savepath = f"data/{args.runid}/training_data.p"

    if os.path.exists(state_savepath) and not args.overwrite:
        state = pickle.load(open(state_savepath, 'rb'))
        print(f"\nLoading saved state data found at {state_savepath}...\n")
    else:
        state = {}

    with open(f"data/{args.runid}/args.txt", 'w') as file:
        file.write(str(sys.argv))
    pickle.dump(args, open(f"data/{args.runid}/args.p", 'wb'))

    print(f"Optimizing utility function {u_str}")

    if args.load_start_config_from_file:
        start_configs = pickle.load(open(args.load_start_config_from_file, 'rb'))
        start_config = start_configs[solver_name, instance_name]
    elif args.dont_use_default_config:
        start_config = solver.configspace.sample_configuration()
    else:
        start_config = solver.configspace.get_default_configuration()

    acband = ACBand(
        solver,
        instances,
        lambda t: u_fn(t, **u_params),
        k=args.k,
        alpha=args.alpha,
        delta=args.delta,
        B=args.B,
        captime=args.captime,
        n0=args.n0,
        start_config=start_config,
        state=state,
        savepath=state_savepath,
    )

    acband.optimize(
        max_cpu_time=args.max_cpu_time,
        max_wallclock_time=args.max_wallclock_time,
    )

    result = acband.guarantee()

    print(f"\nAC-Band best config: id={result['i_star']}, utility={result['utility']:.4f}")
    if result['i_star'] is not None:
        print(acband.get_configuration(result['i_star']))
