# COUP — Continuous, Optimistic Utilitarian Procrastination

COUP searches for algorithm configurations that maximize expected utility
under a user-supplied runtime utility function. At each complete round it
reports an incumbent and bounds on its performance.

## Installation and tests

Run these commands from the repository root in a fresh Python environment.
The pinned dependencies were tested with Python 3.12.

```sh
python -m pip install -r requirements-coup.txt
python -m unittest discover -s tests -v
```

The tests use synthetic runtimes, simulated runsolver output, real ConfigSpace
configuration spaces and real XGBoost models. They require no SAT solver or
benchmark data.

## Run a short ACLib experiment

The examples below use Linux x86-64, the Lingeling CSSC14 binary shipped
with [ACLib](https://bitbucket.org/mlindauer/aclib2/), and the SWGCP instance
set. Other Lingeling releases can have different command-line options.
The commands assume a fresh setup with ACLib and runsolver alongside this
repository. See `solver_paths.txt` and `instance_paths.txt` for other choices.

```sh
git clone https://bitbucket.org/mlindauer/aclib2.git ../aclib2
curl -fL https://data.aclib.net/sat_SWGCP.tar.gz -o ../aclib2/sat_SWGCP.tar.gz
tar -xzf ../aclib2/sat_SWGCP.tar.gz -C ../aclib2
unzip runsolver.zip 'runsolver/runsolverx64/*' -d ..
solver=../aclib2/target_algorithms/sat/lingeling-cssc14/lingeling
instances=../aclib2/instances/sat/data/SWGCP/
chmod +x "$solver" ../runsolver/runsolverx64/runsolver
```

Use a **new run ID**. Earlier COUP checkpoints lack the information needed
to resume safely. This example includes the solver default and stops training
at a budget of 60 solver CPU seconds or 120 wall-clock seconds, whichever
is reached first. COUP checks the budget between calls, so an ongoing
call can finish after the limit.

```sh
python coup_runner.py "$solver" "$instances" --runid=coup_lingeling_SWGCP_seed0 \
    --u='u_pareto k0=0.01 a=1.0' --seed=0 --max_cpu_time=60 --max_wallclock_time=120
python validate.py coup_lingeling_SWGCP_seed0 --seed=98 --captime=3 --max_num_instances=10
```

Validation has its own budget. The example runs each distinct incumbent
on up to 10 instances with a three-second cap per run. The paper's larger
experiments used 24 hours of training and up to 200 validation instances
with a 60-second cap. Use the same validation protocol for all methods in
a comparison.

### Optional SMAC comparison

The repository includes a modified SMAC 2.2.0 package. Install its dependencies
and pandas, then extract the bundled package into the repository root so
`smac_runner.py` imports the modified code. Use the same shell variables
as above.

```sh
python -m pip install 'smac==2.2.0' pandas
unzip smac.zip 'smac/*'
python smac_runner.py "$solver" "$instances" --runid=smac_lingeling_SWGCP_seed0 \
    --u='u_pareto k0=0.01 a=1.0' --seed=0 --max_cpu_time=60 --max_wallclock_time=120 \
    --max_solver_time=3
python validate.py smac_lingeling_SWGCP_seed0 --seed=98 --captime=3 --max_num_instances=10
```

For COUP and SMAC, match the incumbent IDs in `data/<runid>/training_data.p`
to the mean utilities in `data/<runid>/validation_data.p` to compare
recommendations over time.

### Optional calibration

To derive utilities or select a poor starting configuration, first sample
runtimes. Keep the trailing slash on the instance directory. This small
example takes up to 40 runs, each capped at two seconds.

```sh
python sample_runtime_data.py "$solver" "$instances" --num_configs=5 \
    --max_num_instances=4 --num_seeds=2 --captime=2
python derive_utility_functions.py
```

The derived utility parameters and starting configurations are saved under
`data/`. The calibration script reuses saved runtime samples for each
solver and instance set. Use a separate working directory for a different
calibration protocol or deliberately regenerate the samples with `--overwrite`.

## Choosing the COUP variant

- **Full COUP (Algorithm 3).** Use `--dont_use_default_config` to start
  with only `--n0` independent draws (default 50). Subsequent additions
  alternate between model proposals and independent draws, starting
  with a model proposal. The `--no-model` comparison adds only random
  draws. Each independent draw counts even if it repeats a configuration.
- **Prescribed start.** The runner includes the solver default unless
  `--dont_use_default_config` is set. Use `--load_start_config_from_file PATH`
  to include a preselected configuration instead. A prescribed start adds
  one candidate to the initial sample. It can win but never counts toward
  the random sample used for gamma.
- **Simple COUP (Algorithm 2).** Call
  `COUP(solver, instances, u, fixed_configs=configs)` in Python. This keeps
  the supplied set fixed, chooses one configuration by upper bound per round
  and reports the gap over the whole set. There is no quantile claim.

Both algorithms start at a one-second cap. The utility must be nonincreasing
with values in [0, 1]. A solve exactly at the cap counts as completed.
COUP training credits a timeout with the utility at the cap and separately
corrects the lower bound. Validation gives timeouts zero. For SMAC and
Hyperband, when a step or PAR deadline equals the run cap, only completed
runs earn credit at that deadline.

The proposal model uses 100 bootstrap models with 100 boosting rounds and
maximum depth 3. Each bootstrap draws twice the current configuration count,
with replacement, from configurations with observations. Local searches
start at the ten best observed capped means (or all if fewer). Neighbors and
the final proposal compete on ensemble mean, while continuation compares the
ensemble's 95th percentiles. These scores only guide proposals.

## Reproducibility and interruptions

`--seed` determines separate streams for configuration draws, evaluation,
bootstrapping, neighborhood search and the model's candidate pool. Each
configuration introduction gets its own evaluation sequence. A cap increase
reuses the recorded instance and solver seed for each unfinished run. The
analysis assumes the same underlying runtime on a rerun. Physical CPU times
can vary. Check `rerun_conflicts` for runs that subsequently finish at or below
a cap they previously exceeded. A zero count cannot rule out all timing noise.

Reports include the initial choice and one entry per complete round. The last
entry in each of `i_stars`, `epsilon_stars`, `gammas` and `random_counts` belongs
to the same report, before any subsequent addition. Epsilon bounds the gap
to the best random draw. Gamma bounds the probability that a fresh random
draw improves on the incumbent by more than epsilon. The additional
`epsilon_fulls` comparison includes all proposals. Bounds are recomputed at
the current configuration count, so either gap bound can increase.

Repeat a COUP training command with the same run ID and settings to resume
`data/<runid>/training_data.p`. Increase the cumulative time limit if it was
reached. The checkpoint includes the bounds, sample pairs, unfinished work
and stream positions. A stream is reconstructed from the seed, its purpose
and logical indices. Use the same Python environment for the whole experiment.
For new COUP runs, both restart and validation check the contents of the
solver and runsolver executables and the full instance pool against the
training checkpoint.
For resumable runs with a custom Python utility, supply a stable `utility_id`
that identifies both the function and its parameters.

Validation samples without replacement from the training pool using separate
random streams, even when both commands use the same seed. Keep
`validation_data.p.settings` with the scores. If validation settings or
incumbent parameters change, use a new run or explicitly recompute validation
with `validate.py RUNID --overwrite`.

## 2023 International SAT Competition

This separate analysis uses the main track of the
[2023 SAT Competition detailed results](https://satcompetition.github.io/2023/downloads.html).
Extract the CSV into `data/sc2023-detailed-results/results_main_detailed.csv`.

```sh
python -m pip install pandas matplotlib
mkdir -p data/sc2023-detailed-results
curl -fL https://satcompetition.github.io/2023/downloads/sc2023-detailed-results.zip \
    -o data/sc2023-detailed-results.zip
unzip data/sc2023-detailed-results.zip results_main_detailed.csv -d data/sc2023-detailed-results
python satcomp_experiment.py
```

The script saves plots under `img/`. A PAR-2 score of 10,000 indicates an
unsolved run. Such runs earn zero PAR and step utility. The exponential
utility analysis uses the capped time of 5,000 seconds.
