import sys
from functools import partial

import numpy as np
import matplotlib.pyplot as plt

from bayesbay.prior import UniformPrior
from bayesbay.parameterization import Parameterization
from bayesbay.discretization import Voronoi1D
from bayesbay.likelihood import Target, LogLikelihood
from bayesbay import BayesianInversion

sys.path.append('/home/joni/Schreibtisch/bayesbay/')
from forward import gpell_forward, disba_forward

#%% Load HVSR Curve and cut to desired frequency range

f_max =  30

freq_obs, amp_obs = np.loadtxt('/home/joni/Schreibtisch/synth.model', skiprows=2, unpack=True)
mask = freq_obs <= f_max

freq_obs = freq_obs[mask]
amp_obs = amp_obs[mask]


forward_func = partial(gpell_forward, measured_frequencies=freq_obs)
# forward_func = partial(disba_forward, measured_frequencies=freq_obs)


#%% Set up and run inversion

vs = UniformPrior('vs', 
                  vmin=[50, 500, 1500],
                  vmax=[1000, 4000, 6000],
                  position=[0, 15, 40],
                  perturb_std=150)
    
    
voronoi = Voronoi1D(
    name="voronoi", 
    vmin=0,
    vmax=250,
    perturb_std=5,
    n_dimensions=None,
    n_dimensions_min=2,
    n_dimensions_max=20,
    parameters=[vs], 
    birth_from='neighbour'
)

params = Parameterization([voronoi])

target = Target('target', dobs=amp_obs)
likelihood = LogLikelihood(targets=target, fwd_functions=forward_func)

inversion = BayesianInversion(
    parameterization=params, 
    log_likelihood=likelihood,
    n_chains=5)

inversion.run(
    sampler=None, 
    n_iterations=1000, 
    burnin_iterations=250, 
    save_every=20,
    verbose=True,
)

for chain in inversion.chains:
    chain.print_statistics()
    
results = inversion.get_results(concatenate_chains=True)

#%%

sampled_voronoi_nuclei = results['voronoi.discretization']
sampled_thickness = [Voronoi1D.compute_cell_extents(n) for n in sampled_voronoi_nuclei]
sampled_vs = results['voronoi.vs']
interp_depths = np.linspace(0, 50, 500)
statistics_vs = Voronoi1D.get_tessellation_statistics(
    sampled_thickness, sampled_vs, interp_depths, input_type='extents'
    )

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 8), gridspec_kw={'width_ratios': [2.5, 1]})
ax1, cbar = Voronoi1D.plot_tessellation_density(sampled_thickness, 
                                                sampled_vs, 
                                                input_type='extents', 
                                                ax=ax1, 
                                                cmap='binary') 
                                                # vmin=0, 
                                                # vmax=5)

ax1.plot(statistics_vs['mean'], interp_depths, 'b', lw=2, label='Vs Ensemble Mean')
ax1.plot(statistics_vs['median'], interp_depths, 'r', lw=2, label='Vs Ensemble Median')
ax1.set_xlabel("Vs [m/s]")
ax1.set_ylabel("Depth [m]")
ax1.legend()

Voronoi1D.plot_interface_hist(sampled_voronoi_nuclei, bins=100, ec='w', ax=ax2)
ax2.tick_params(labelleft=False)
ax2.set_ylabel('')
ax2.set_ylim(*ax1.get_ylim())
plt.tight_layout()
plt.show()


#%%

d_pred = np.array(results['target.dpred'])
percentiles = np.percentile(d_pred, (10, 90), axis=0)

# Predicted dispersion curves
fig, ax1 = plt.subplots(figsize=(6, 6))
ax1.plot(freq_obs, amp_obs, 'ro', label='Observations')
ax1.fill_between(freq_obs, percentiles[0], percentiles[1], color='r', alpha=0.2, label='Inferred Data (10th-90th percentiles)', zorder=100)
ax1.set_xlabel('Frequency [Hz]')
ax1.set_ylabel('Amplitude')
ax1.grid()
ax1.legend()