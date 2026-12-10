import os
import argparse
import pickle
import math
import numpy as np

from solver import Solver
from utils import ensure_directory, random_seed, safe_save, u_pareto, u_geometric, u_exp, u_step, u_unif


def print_stats(data, tag):
    print(f"{tag}: min={np.min(data):.4f}, max={np.max(data):.4f}, mean={np.mean(data):.4f}, default={data[0]:.4f}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--mintime', help="the smallest time we can measure and will consider", nargs='?', default=.0005, type=int)

    args = parser.parse_args()

    ensure_directory("data")

    with open("solver_paths.txt") as file:
        solver_paths = [line.rstrip() for line in file if line.strip()]

    with open("instance_paths.txt") as file:
        instance_paths = [line.rstrip() for line in file if line.strip()]    

    utility_functions_hard = {}
    utility_functions_bespoke = {}
    utility_functions_matched = {}
    
    worst_configs_hard = {}
    worst_configs_bespoke = {}
    worst_configs_matched = {}

    for solver_path in solver_paths:
        solver_name = solver_path.split('/')[-1]
        for instance_path in instance_paths:
            instance_name = instance_path.split('/')[-2]

            savepath = f"data/runtime_data_{solver_name}_{instance_name}.p"

            if os.path.exists(savepath):
                results = pickle.load(open(savepath, 'rb'))
                num_configs = len(results)
                runtimes = np.zeros((num_configs, *results[0]['runtimes'].shape))
                for i in range(num_configs):
                    runtimes[i, :, :] = results[i]['runtimes']

                t_min = np.min(runtimes)
                t_max = np.max(runtimes)
                t_mean = np.mean(runtimes)
                assert t_min > args.mintime
                a = math.log(.5) / math.log(args.mintime / t_min)

                utility_functions_hard[(solver_name, instance_name)] = (u_pareto, {'k0': args.mintime, 'a': a})
                utility_functions_bespoke[(solver_name, instance_name)] = (u_geometric, {'k0': t_min, 'k1': t_max})
                utility_functions_matched[(solver_name, instance_name)] = (u_exp, {'k0': t_mean})

                u_vect_hard = np.vectorize(lambda t: u_pareto(t, args.mintime, a))
                u_vect_bespoke = np.vectorize(lambda t: u_geometric(t, t_min, t_max))
                u_vect_matched = np.vectorize(lambda t: u_exp(t, t_mean))

                utilites_hard = u_vect_hard(runtimes)
                utilites_bespoke = u_vect_bespoke(runtimes)
                utilites_matched = u_vect_matched(runtimes)

                means_hard = np.mean(utilites_hard, axis=(1,2))
                means_bespoke = np.mean(utilites_bespoke, axis=(1,2))
                means_matched = np.mean(utilites_matched, axis=(1,2))

                worst_config_id_hard = np.argmin(means_hard)
                worst_config_id_bespoke = np.argmin(means_bespoke)
                worst_config_id_matched = np.argmin(means_matched)

                worst_configs_hard[(solver_name, instance_name)] = results[worst_config_id_hard]['config']
                worst_configs_bespoke[(solver_name, instance_name)] = results[worst_config_id_bespoke]['config']
                worst_configs_matched[(solver_name, instance_name)] = results[worst_config_id_matched]['config']

                print_stats(means_hard, "hard   ")
                print_stats(means_bespoke, "bespoke")
                print_stats(means_matched, "matched")

            else:
                print(f"No saved data for {solver_name} and {instance_name}...")

    safe_save(utility_functions_hard, "data/derived_utility_functions_hard.p")
    safe_save(utility_functions_bespoke, "data/derived_utility_functions_bespoke.p")
    safe_save(utility_functions_matched, "data/derived_utility_functions_matched.p")

    safe_save(worst_configs_hard, "data/derived_worst_configs_hard.p")
    safe_save(worst_configs_bespoke, "data/derived_worst_configs_bespoke.p")
    safe_save(worst_configs_matched, "data/derived_worst_configs_matched.p")



    









