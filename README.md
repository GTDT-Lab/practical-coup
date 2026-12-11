# COUP - Continuous, Optimistic Utilitarian Procrastination 

COUP is a utilitarian algorithm configuration procedure that offers theoretical guarantees. 

## Setup 

The following basic elements are required. 

### ACLib

Download ACLib (into the repo's parent directory):
```
cd ../
git clone https://bitbucket.org/mlindauer/aclib2.git
```

Install requirements:
```
cd aclib2/
pip install -r requirements.txt
```

The different instance sets are described listed at [https://bitbucket.org/mlindauer/aclib2/src/master/](https://bitbucket.org/mlindauer/aclib2/src/master/). To download the instances use 
```
wget http://data.aclib.net/YYY.tar.gz
tar xvfz YYY.tar.gz
```
where 'YYY' is the name of the instance set. For example, `YYY` may be `sat_SWGCP`.


### SMAC 
Unzip the `smac.zip` file into the repo directory. 


### Runsolver 
Unzip the `runsolver.zip` file in the parent directory and the executable should be available at `runsolver/runsolverx64/runsolver`. 


### Defining Utility Functions from Pre-training Data

Run sampled configurations on sampled instances with different seeds. Here for the `lingeling` solver on the `SWGCP` instance set. 
```
python sample_runtime_data.py ../aclib2/target_algorithms/sat/lingeling-cssc14/lingeling ../aclib2/instances/sat/data/SWGCP/
```

Use the sampled data to derive specific parameter values for the utility functions used in experiments, and to find the worst sampled configuration to use as a starting point: 
```
python derive_utility_functions.py
```


## Running An Example ACLib Experiment 

We walk through how to make one comparison. Reproducing the full results is then just a matter of repeating this with different arguments. 

Use COUP and SMAC to configure the `lingeling` solver on the `SWGCP` instance set using a Pareto utility function:
```
python coup_runner.py ../aclib2/target_algorithms/sat/lingeling-cssc14/lingeling ../aclib2/instances/sat/data/SWGCP/ --runid=coup_lingeling_SWGCP_seed0 --u='u_pareto k0=0.01 a=1.0' --seed=0
python smac_runner.py ../aclib2/target_algorithms/sat/lingeling-cssc14/lingeling ../aclib2/instances/sat/data/SWGCP/ --runid=smac_lingeling_SWGCP_seed0 --u='u_pareto k0=0.01 a=1.0' --seed=0
```

Validate the results; compare the performance of each incumbent configuration returned over time:
```
python validate.py coup_lingeling_SWGCP_seed0 
python validate.py smac_lingeling_SWGCP_seed0 
```

Having done this for 20 seeds and all 4 solvers, we plot the results:
```
python compare_runs.py --runtags coup smac --instancesets SWGCP
```


## International SAT Competition Experiments

Data from the 2022 International SAT Competition is available from https://satcompetition.github.io/2022/downloads.html. Download and unpack the data into a folder named `data`. Use:
```
wget https://satcompetition.github.io/2022/downloads/sc2022-detailed-results.zip
```

Then run the experiments:
```
python satcomp_experiment.py
```





