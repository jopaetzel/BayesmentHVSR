# BayesmentHVSR
A python tool for transdimensional MCMC inversion of horizontal-to-vertical spectral ratios (HVSR, H/V)

- MCMC sampling is handled by [_BayesBay_](https://github.com/fmagrini/bayes-bay) (Magrini et al. 2025)
- forward computatio is done via the _gpell_ module of [_Geopsy_](https://www.geopsy.org/) (Wathelet et al. 2020) which models the HVSR curves as the Rayleigh wvae ellipticity spectrum
