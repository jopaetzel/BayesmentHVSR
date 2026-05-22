"""Script that runs inversion for a single curve and saves the ouput

Author
------
Jonas Pätzel

"""

import sys
from functools import partial

import numpy as np
from bayesbay.prior import UniformPrior
from bayesbay.parameterization import Parameterization
from bayesbay.discretization import Voronoi1D
from bayesbay.likelihood import Target, LogLikelihood
from bayesbay.samplers import SimulatedAnnealing
from bayesbay import BayesianInversion

sys.path.append('/home/joni/Schreibtisch/bayesbay/')
from forward import disba_forward, gpell_forward

#%% Load HVSR Curve and cut to desired frequency range

f_min = 1
f_max = 30

freq_obs, amp_obs = np.loadtxt('/home/joni/Schreibtisch/synth.model', skiprows=2, unpack=True)

mask = (freq_obs >= f_min) & (freq_obs <= f_max)
freq_obs, amp_obs = freq_obs[mask], amp_obs[mask]


#%% Choose desired forward function

# forward_func = partial(gpell_forward, measured_frequencies=freq_obs)
forward_func = partial(disba_forward, measured_frequencies=freq_obs)


#%% Set up and run inversion

# vS prior
vs = UniformPrior('vs',
                  vmin=[50, 1500],
                  vmax=[1000, 6000],
                  position=[0, 40],
                  perturb_std=150)

# vP/vS prior
vpvs = UniformPrior('vpvs',
                    vmin=1.4,
                    vmax=2.7,
                    perturb_std=0.2
                    )

# Discretization
voronoi = Voronoi1D(name="voronoi",
                    vmin=0,               # minimum depth
                    vmax=250,             # maximum depth
                    perturb_std=5,        # std of depth pertubations
                    n_dimensions=None,    # in case of fixed number of layers
                    n_dimensions_min=2,   # minimum number of layers
                    n_dimensions_max=20,  # maximum bumber of layers
                    parameters=[vs, vpvs],# list of the free parameters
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

for chain in inversion.chains:
    chain.print_statistics()