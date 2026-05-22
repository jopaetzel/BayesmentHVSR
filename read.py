"""Function definitions for parsing HVSR computation outputs of Geopsy (Wathelet et al. 2020)
and hvsrpy (Vantassel 2025).

Author
------
Jonas Pätzel

"""

import numpy as np

def read_geopsy(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Reads Geopsy .hv output file from ``path``
    """

    return np.loadtxt(path, comments='#', usecols=(0,1), unpack=True)


def read_hvsrpy(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Reads hvsrpy output file from ``path``
    """
    with open(path, 'r') as file:
        for i, line in enumerate(file):
            if line.startswith('# frequency (Hz)'):
                start_line = i + 1
                break

    return np.loadtxt(path, skiprows=start_line, delimiter=',', usecols=(0, -2), unpack=True)