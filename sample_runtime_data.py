import os
import argparse
import pickle
import math
import numpy as np

from solver import Solver
from utils import ensure_directory, random_seed, safe_save




if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("solver", help="path to solver")
    parser.add_argument("instancedir", help="path to instance directory")
    parser.add_argument('--num_configs', help="number of configurations to run", nargs='?', default=200, type=int)
    parser.add_argument('--max_num_instances', help="max number of instances to run", nargs='?', default=30, type=int)
    parser.add_argument('--num_seeds', help="number of seeds to run", nargs='?', default=5, type=int)
    parser.add_argument('--captime', help="max time to spend on runs, seconds", nargs='?', default=20, type=float)
    parser.add_argument('--seed', help="random seed", nargs='?', default=98, type=int)
    parser.add_argument('--runsolver', help="path to runsolver", default="../runsolver/runsolverx64/runsolver", type=str)
    parser.add_argument('--overwrite', help="overwrite existing data for this runid", action='store_true')

    args = parser.parse_args()

    ensure_directory("data")

    instance_name = args.instancedir.split('/')[-2]
    solver_name = args.solver.split('/')[-1]

    savepath = f"data/runtime_data_{solver_name}_{instance_name}.p"

    solver = Solver(args.solver, args.runsolver, seed=args.seed)
    configs = [solver.configspace.get_default_configuration()] + [solver.configspace.sample_configuration() for _ in range(args.num_configs - 1)]

    instances = [os.path.join(args.instancedir, f) for f in os.listdir(args.instancedir) if f.endswith('.cnf')]
    instances.sort() # sort for reproducibility 
    np.random.seed(args.seed)
    np.random.shuffle(instances)

    max_num_instances = min(args.max_num_instances, len(instances))
    instances = instances[:max_num_instances]

    seeds = random_seed(args.num_seeds)

    if os.path.exists(savepath) and not args.overwrite:
        results = pickle.load(open(savepath, 'rb'))
    else:
        results = {}

    for i, config in enumerate(configs):
        if i in results:
            print(f"\nLoading data for config {i}")
        else:
            print(f"\nRUNNING config {i}")
            results[i] = {'config': config, 'runtimes': np.zeros((max_num_instances, args.num_seeds))}
            runtimes = np.zeros((max_num_instances, args.num_seeds))
            for j, instance in enumerate(instances):
                for s, seed in enumerate(seeds):

                    t = solver.dorun(config, instance, seed, args.captime)
                    results[i]['runtimes'][j, s] = t

                    print(f"config={i}, instance={j}, seed={s}, time={t:.4f}")

            safe_save(results, savepath)
    
    print("\nFinished running.")



