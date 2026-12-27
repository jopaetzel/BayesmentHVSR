"""Script that runs inversion for a single curve and saves the ouput

Author
------
Jonas Pätzel

Warning
-------
The gpell forward function is slower than disba and tends to fail or stall on
some models, which can hold up a chain. Using disba is recommended.

"""

import pickle
import sys
from functools import partial
from pathlib import Path

import numpy as np
from bayesbay.prior import UniformPrior
from bayesbay.parameterization import Parameterization
from bayesbay.discretization import Voronoi1D
from bayesbay.likelihood import Target, LogLikelihood
from bayesbay.samplers import SimulatedAnnealing
from bayesbay import BayesianInversion

sys.path.append('/home/joni/Schreibtisch/bayesbay/')
from forward import disba_forward, gpell_forward
from read import read_hvsrpy, read_geopsy

#%% Load HVSR Curve and cut to desired frequency range

input_path = Path('/home/joni/Schreibtisch/synth.model')
output_path = input_path.with_suffix('.pkl')    # results file, overwritten if it exists

f_min = 1
f_max = 30

freq_obs, amp_obs = np.loadtxt(input_path, skiprows=2, unpack=True)
#freq_obs, amp_obs = read_geopsy(input_path)
std_obs = None    # optional: standard deviation of the HVSR curve, only stored with the results

mask = (freq_obs >= f_min) & (freq_obs <= f_max)
freq_obs, amp_obs = freq_obs[mask], amp_obs[mask]
if std_obs is not None:
    std_obs = std_obs[mask]


#%% Choose desired forward function

# forward_func = partial(gpell_forward, measured_frequencies=freq_obs,
#                        gpell_path='/usr/local/Geopsy.org/bin/gpell')
forward_func = partial(disba_forward, measured_frequencies=freq_obs)


#%% Set up and run inversion

# The forward functions adapt to the parameters passed to Voronoi1D below:
#   vs          always required
#   vpvs or vp  optional (not both), otherwise vP is computed from vS (Brocher 2005);
#               vpvs is the default and recommended
#   rho         optional, otherwise density is computed from vP (Brocher 2005)
# Units: m/s and kg/m³

# vS prior
vs = UniformPrior('vs',
                  vmin=[50, 1500],
                  vmax=[1000, 6000],
                  position=[0, 40],
                  perturb_std=150)

# vP/vS prior (optional, default and recommended)
vpvs = UniformPrior('vpvs',
                    vmin=1.4,
                    vmax=2.7,
                    perturb_std=0.2
                    )

# vP prior (optional, alternative to the recommended vP/vS)
# models with vP/vS <= sqrt(4/3) are rejected
# vp = UniformPrior('vp',
#                   vmin=[300, 2500],
#                   vmax=[2000, 8000],
#                   position=[0, 40],
#                   perturb_std=300)

# Density prior (optional)
# rho = UniformPrior('rho', 
#                    vmin=1500, 
#                    vmax=3000, 
#                    perturb_std=100
#                    )

# Discretization
voronoi = Voronoi1D(name="voronoi",
                    vmin=0,               # minimum depth
                    vmax=250,             # maximum depth
                    perturb_std=5,        # std of depth pertubations
                    n_dimensions=None,    # in case of fixed number of layers
                    n_dimensions_min=2,   # minimum number of layers
                    n_dimensions_max=20,  # maximum bumber of layers
                    parameters=[vs, vpvs],# list of the free parameters, e.g. [vs, vpvs] (recommended), [vs, vpvs, rho], [vs]
                    birth_from='prior'    # birth of new layers from "prior" or "neighbour"
                    )


# Inversion target
target = Target('target',
                dobs=amp_obs,
                std_min=0.05,
                std_max=2.5,
                std_perturb_std=0.3,
                noise_is_correlated=True,
                correlation_min=0.4,
                correlation_max=0.99
                )

params = Parameterization([voronoi])
likelihood = LogLikelihood(targets=target, fwd_functions=forward_func)

inversion = BayesianInversion(parameterization=params,
                              log_likelihood=likelihood,
                              n_chains=5) # Number of Markov chains


#%% Run inversion
inversion.run(sampler=SimulatedAnnealing(temperature_start=200),
              n_iterations=1000000,
              burnin_iterations=500000,
              save_every=200,
              verbose=False
              )

# for chain in inversion.chains:
#     chain.print_statistics()


#%% Save results

results = inversion.get_results(concatenate_chains=False)

# add observed data and noise bounds
results['freq_obs'], results['amp_obs'], results['hv_std'] = freq_obs, amp_obs, std_obs
results['target_std_min'], results['target_std_max'] = target.std_min, target.std_max

with open(output_path, 'wb') as f:
    pickle.dump(results, f)
