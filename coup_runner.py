import argparse
import os
import pickle
import signal
import subprocess
import sys
from pathlib import Path

from coup import COUP
from solver import Solver
from utils import parse_u, safe_save, u_to_str


def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("solver", help="path to solver")
    parser.add_argument("instancedir", help="path to instance directory")
    parser.add_argument('--runid', required=True, help="a string to identify the run")
    parser.add_argument('--u', help="utility function", default="u_pareto k0=.01 a=1", type=parse_u)
    parser.add_argument('--seed', help="master seed", default=98, type=int)
    parser.add_argument('--runsolver', default="../runsolver/runsolverx64/runsolver")
    parser.add_argument('--overwrite', help="restart this run from scratch", action='store_true')
    start = parser.add_mutually_exclusive_group()
    start.add_argument('--dont_use_default_config', action='store_true',
                       help="start with only n0 random draws (Algorithm 3)")
    start.add_argument('--load_start_config_from_file',
                       help="supply an extra prescribed start instead of the solver default")

    parser.add_argument('--delta', help="failure probability", default=.01, type=float)
    parser.add_argument('--k0', help="initial captime in seconds", default=1, type=float, choices=[1])
    parser.add_argument('--n0', help="initial independent draws, excluding a prescribed start",
                        default=50, type=int)
    parser.add_argument('--max_wallclock_time', default=1e10, type=float)
    parser.add_argument('--max_cpu_time', default=1e10, type=float)
    parser.add_argument('--savemod', help="checkpoint interval in rounds", default=50, type=int)
    parser.add_argument('--printmod', help="progress interval in rounds", default=50, type=int)
    parser.add_argument('--model', help="alternate model proposals and independent draws",
                        default=True, action=argparse.BooleanOptionalAction)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    u_fn, u_params = args.u
    solver = Solver(args.solver, args.runsolver, seed=args.seed)
    instances = sorted(os.path.join(args.instancedir, f) for f in os.listdir(args.instancedir)
                       if f.endswith('.cnf'))
    run_dir = Path('data') / args.runid
    run_dir.mkdir(parents=True, exist_ok=True)
    savepath = run_dir / 'training_data.p'
    state = None
    if savepath.exists() and not args.overwrite:
        with savepath.open('rb') as file:
            state = pickle.load(file)
        print(f"Resuming {savepath}")

    if args.load_start_config_from_file:
        with open(args.load_start_config_from_file, 'rb') as file:
            starts = pickle.load(file)
        start = starts[solver.name, Path(args.instancedir).name]
    elif args.dont_use_default_config:
        start = None
    else:
        start = solver.configspace.get_default_configuration()

    coup = COUP(solver, instances, lambda t: u_fn(t, **u_params),
                delta=args.delta, n0=args.n0, k0=args.k0, state=state,
                start_config=start, savepath=savepath, usemodel=args.model,
                seed=args.seed, utility_id=u_to_str(args.u))

    # Only replace run metadata after checking checkpoint compatibility.
    if not state:
        coup.save_state()
        safe_save(args, str(run_dir / 'args.p'))
        command = sys.argv if argv is None else [sys.argv[0], *argv]
        (run_dir / 'args.txt').write_text(str(command), encoding='utf-8')

    # Defer Ctrl+C to a safe boundary between solver calls. Do not serialize
    # partially applied averages, reports or changes to the candidate set.
    stopped = False

    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True

    previous = signal.signal(signal.SIGINT, request_stop)
    try:
        result = coup.optimize(max_cpu_time=args.max_cpu_time,
                               max_wallclock_time=args.max_wallclock_time,
                               savemod=args.savemod, printmod=args.printmod,
                               interrupted=lambda: stopped)
    except (RuntimeError, subprocess.CalledProcessError):
        # Ctrl+C can terminate runsolver before its timing report is complete.
        # COUP has already saved the unfinished pull in this case.
        if not stopped:
            raise
        result = coup.guarantee()
    finally:
        signal.signal(signal.SIGINT, previous)

    print(f"Last complete COUP report: {result}")
    print(coup.get_configuration(result['i_star']))
    if coup.rerun_conflicts:
        print(f"Warning: {coup.rerun_conflicts} reruns contradicted earlier timeouts. "
              "The fixed-runtime assumption failed for this trace.")
    return result


if __name__ == "__main__":
    main()
