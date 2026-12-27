# BayesmentHVSR

Python codes for transdimensional Bayesian inversion of horizontal-to-vertical spectral ratios (HVSR, H/V).

- MCMC sampling is handled by [_BayesBay_](https://github.com/fmagrini/bayes-bay) (Magrini et al. 2025).
- HVSR curves are modelled as Rayleigh wave ellipticity, either through [_disba_](https://github.com/keurfonluu/disba) (Luu 2024) or the _gpell_ module of [_Geopsy_](https://www.geopsy.org/) (Wathelet et al. 2020).

## Scripts

| Script | Description |
|---|---|
| `inversion.py` | Loads a single HVSR curve, sets up the priors, runs the Bayesian inversion for a layered velocity model, and saves the results to a pickle file. |
| `forward.py` | Computes the theoretical Rayleigh wave ellipticity curve of a velocity model with _disba_ or _gpell_. |
| `read.py` | Reads HVSR curves from the output files of _Geopsy_ and [_hvsrpy_](https://github.com/jpvantassel/hvsrpy) (Vantassel 2025). |
| `postprocess.py` | Cleans up saved inversion results by removing Markov chains that failed or fit the observed curve worst. |
