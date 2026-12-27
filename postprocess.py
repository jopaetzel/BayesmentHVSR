"""Function definitions for cleaning up inversion results by removing failed or
poorly fitting Markov chains

Author
------
Jonas Pätzel

"""

import numpy as np

def remove_chains(results: dict, indices_to_remove: list[int]) -> dict:
    """Removes the chains with the given indices from ``results`` (modified in place)
    """
    # entries stored per chain are lists, observed data and noise bounds are not
    for key in list(results.keys()):
        if isinstance(results[key], list):
            for idx in sorted(indices_to_remove, reverse=True):
                if idx < len(results[key]):
                    results[key].pop(idx)
    return results


def remove_nan_and_outliers(results: dict, fraction: float) -> dict:
    """Removes chains that contain only NaNs and the worst-fitting chains

    Parameters
    ----------
    results : dict
        Results saved by ``inversion.py`` (one list entry per chain), modified
        in place.
    fraction : float
        Fraction of chains with the highest misfit to remove, e.g. 0.1. At
        least one chain is always removed.

    Returns
    -------
    dict
        Results without the removed chains.
    """
    amp_obs = results['amp_obs']

    nan_only_chains = []

    # ---- 1. Remove all-NaN chains ----
    for i in range(len(results['target.dpred'])):
        chain_array = np.vstack(results['target.dpred'][i])
        if np.isnan(chain_array).all():
            nan_only_chains.append(i)

    print(f"Chains removed (all-NaN models): {nan_only_chains}")
    results = remove_chains(results, nan_only_chains)

    # ---- 2. Compute median misfit per chain ----
    chain_misfits = []

    for i in range(len(results['target.dpred'])):
        chain = np.vstack(results['target.dpred'][i])

        misfits = np.nanmean((chain - amp_obs) ** 2, axis=1)
        chain_misfits.append(np.nanmedian(misfits))

    chain_misfits = np.array(chain_misfits)

    # ---- 3. Remove worst-performing chains ----
    n_remove = max(1, int(fraction * len(chain_misfits)))
    worst_chains = np.argsort(chain_misfits)[-n_remove:]

    # indices refer to the chains left after step 1
    print(f"Chains removed (worst {fraction:.0%} median misfit): {worst_chains.tolist()}")

    results = remove_chains(results, worst_chains)

    return results