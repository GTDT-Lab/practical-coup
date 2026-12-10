import os
import sys
import argparse
import pickle
import numpy as np

from solver import Solver
from spc import SPC
from utils import ensure_directory


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    ## experimental setup
    parser.add_argument("solver", help="path to solver")
    parser.add_argument("instancedir", help="path to instance directory")
    parser.add_argument('--runid', help="a string to help identify the run", type=str)
    parser.add_argument('--seed', help="random seed", nargs='?', default=98, type=int)
    parser.add_argument('--runsolver', help="path to runsolver", default="../runsolver/runsolverx64/runsolver", type=str)
    parser.add_argument('--overwrite', help="overwrite existing data for this run", action='store_true')
    parser.add_argument('--dont_use_default_config', help="start with a random config instead of the solver's default", action='store_true')
    parser.add_argument('--load_start_config_from_file', help="load the starting configuration from a given file path", nargs='?', default=None, type=str)

    ## spc parameters
    parser.add_argument('--n0', help="number of configurations to sample initially", nargs='?', default=50, type=int)
    parser.add_argument('--k0', help="initial captime", nargs='?', default=1, type=float)
    parser.add_argument('--theta_multiplier', help="captime growth factor on timeout", nargs='?', default=2, type=float)
    parser.add_argument('--max_wallclock_time', help="max wallclock time for SPC, seconds", nargs='?', default=1e10, type=float)
    parser.add_argument('--max_cpu_time', help="max cpu time for SPC, seconds", nargs='?', default=1e10, type=float)
    parser.add_argument('--savemod', help="save state every this many iterations", nargs='?', default=50, type=int)
    parser.add_argument('--printmod', help="print progress every this many iterations", nargs='?', default=50, type=int)

    args = parser.parse_args()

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

    if args.load_start_config_from_file:
        start_configs = pickle.load(open(args.load_start_config_from_file, 'rb'))
        start_config = start_configs[solver_name, instance_name]
    elif args.dont_use_default_config:
        start_config = solver.configspace.sample_configuration()
    else:
        start_config = None

    print(f"Running SPC with n0={args.n0}, k0={args.k0}, theta_multiplier={args.theta_multiplier}")

    spc = SPC(
        solver,
        instances,
        n0=args.n0,
        k0=args.k0,
        theta_multiplier=args.theta_multiplier,
        start_config=start_config,
        state=state,
        savepath=state_savepath,
    )

    print("Optimizing SPC ...")
    spc.optimize(
        max_cpu_time=args.max_cpu_time,
        max_wallclock_time=args.max_wallclock_time,
        savemod=args.savemod,
        printmod=args.printmod,
    )

    result = spc.guarantee()

    print(f"\nSPC best config: id={result['i_star']}, num_active={result['num_active']}")
    print(spc.get_configuration(result['i_star']))
