"""Function definitions for Rayleigh-wave ellipticity calculation using disba
and Geopsy-gpell

Author
------
Jonas Pätzel
"""

import numpy as np
import bayesbay
import subprocess
from io import StringIO
from bayesbay.discretization import Voronoi1D
from disba import Ellipticity

def vp_brocher(vS: np.ndarray | float) -> np.ndarray | float:

    """Compute empirical P-wave velocity (vP) as a function of S-wave
    velocity (vS), based on Brocher (2005): "Empirical Relations between
    Elastic Wavespeeds and Density in the Earth’s Crust".

    Parameters
    ----------
    vs : float or np.ndarray
        S-wave velocity in m/s.

    Returns
    -------
    float or np.ndarray
        Corresponding P-wave velocity in m/s.
    """
    return (0.9409 + 2.0947*(vS/1000)
            - 0.8206*(vS/1000)**2
            + 0.2683*(vS/1000)**3
            - 0.0251*(vS/1000)**4) * 1000

def rho_brocher(vP: np.ndarray | float) -> np.ndarray | float:

    """Compute empirical density (ρ) as a function of P-wave velocity (vP),
    based on Brocher (2005): "Empirical Relations between Elastic Wavespeeds
    and Density in the Earth’s Crust".

    Parameters
    ----------
    vp : float or np.ndarray
        P-wave velocity in m/s.

    Returns
    -------
    float or np.ndarray
        Corresponding density in kg/m³.
    """
    return (1.6612*(vP/1000)
            - 0.4721*(vP/1000)**2
            + 0.0671*(vP/1000)**3
            - 0.0043*(vP/1000)**4
            + 0.000106*(vP/1000)**5) * 1000


def elastic_parameters(voronoi: bayesbay.ParameterSpaceState
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collects vP, vS and density of each layer, depending on which free
    parameters were defined in the inversion.

    - vS: must always be defined ("vs")
    - vP: computed from "vpvs" (default, recommended) or taken from "vp" if
      one of them is defined, otherwise computed from vS (Brocher 2005)
    - density: taken from "rho" if defined, otherwise computed from vP
      (Brocher 2005)

    Parameters
    ----------
    voronoi : bayesbay.ParameterSpaceState
        State of the Voronoi discretization.

    Returns
    -------
    vp, vs, rho : np.ndarray
        P-wave velocity (m/s), S-wave velocity (m/s) and density (kg/m³).

    Raises
    ------
    ValueError
        If "vs" is missing, both "vpvs" and "vp" are defined, or a parameter
        name is unknown. Also if "vp" is defined and vP/vS <= sqrt(4/3) in
        any layer.
    """
    names = set(voronoi.param_values) - {"discretization"}

    unknown = names - {"vs", "vp", "vpvs", "rho"}
    if unknown:
        raise ValueError(f"unknown parameter(s) {sorted(unknown)}, "
                         "use 'vs', 'vpvs', 'vp' or 'rho'")
    if "vs" not in names:
        raise ValueError("parameter 'vs' must be defined")
    if "vp" in names and "vpvs" in names:
        raise ValueError("define either 'vpvs' (recommended) or 'vp', not both")

    vs = voronoi["vs"]

    if "vp" in names:
        vp = voronoi["vp"]
        # vP and vS are sampled independently here, so reject unphysical models
        # (negative bulk modulus); BayesBay discards proposals that raise
        if np.any(vp <= np.sqrt(4/3) * vs):
            raise ValueError("unphysical model: vP/vS must exceed sqrt(4/3)")
    elif "vpvs" in names:
        vp = vs * voronoi["vpvs"]
    else:
        vp = vp_brocher(vs)

    rho = voronoi["rho"] if "rho" in names else rho_brocher(vp)

    return vp, vs, rho


def disba_forward(state: bayesbay.ParameterSpaceState,
                  measured_frequencies: np.ndarray) -> np.ndarray:
    """Computes Rayleigh-wave ellipticity for given velocity model using
    disba (Luu 2024)

    Parameters
    ----------
    state : bayesbay state
        Parameter space state.
    measured_frequencies : np.array
        Frequencies of observed HVSR.

    Returns
    -------
    array
        Theorectical ellipticity curve for passed model parameters.

    """

    # unpack parameter space state
    voronoi = state["voronoi"]
    vp, vs, rho = elastic_parameters(voronoi)

    # compute layer thicknesses
    d = Voronoi1D.compute_cell_extents(voronoi["discretization"])

    # build velocity model with [thickness, vP, vS, density] in correct units
    velocity_model = np.column_stack((d/1000, vp/1000, vs/1000, rho/1000))

    # compute ellipticity
    ell = Ellipticity(*velocity_model.T)
    periods=np.flip(1/measured_frequencies)
    rel = np.array(ell(periods, mode=0).ellipticity)
    # incomplete disba output for unphysical models: raise so that BayesBay discards
    # the model (returning NaNs would block a chain that starts from such a model)
    if len(rel) != len(measured_frequencies):
        raise ValueError("disba returned an incomplete ellipticity curve")
    return np.flip(abs(rel))

def gpell_forward(state: bayesbay.ParameterSpaceState,
                  measured_frequencies: np.ndarray,
                  gpell_path: str) -> np.ndarray:

    """Computes Rayleigh-wave ellipticity for given velocity model using 
    Geopsy-gpell (Wathelet et al. 2020)

    Parameters
    ----------
    state : bayesbay state
        Parameter space state.
    measured_frequencies : np.array
        Frequencies of observed HVSR.
    gpell_path : str
        Path to gpell .bin file, can be found by ``which gpell``.

    Returns
    -------
    ellipticity
        Theorectical ellipticity curve for passed model parameters.

    Raises
    ------
    RuntimeError
        Errors thrown by gpell command.

    """

    # unpack parameter space state
    voronoi = state["voronoi"]
    vp, vs, rho = elastic_parameters(voronoi)

    # compute layer thicknesses
    d = Voronoi1D.compute_cell_extents(voronoi["discretization"])

    # extract frequency range of HVSR cruve  and compute number of samples
    fmin, fmax = float(np.min(measured_frequencies)), float(np.max(measured_frequencies))
    n_samples = max(200, int(len(measured_frequencies) * 10))

    # build model string:
    d[-1] = 0.0                                    # half-space "thickness"
    cmd_lines = [str(voronoi.n_dimensions)]        # line with total number of layers
    for di, vpi, vsi, ri in zip(d, vp, vs, rho):   # write layers
        cmd_lines.append(f"{di} {vpi} {vsi} {ri}")

    cmd_text = "\n".join(cmd_lines) + "\n"

    # gpell options:
    args = [gpell_path,
            "-c",                                  # -c -> output curves only (no extra markup)
            "-s", "frequency",                     # -s frequency -> sample regularly in frequency
            "-n", str(n_samples),                  # -n N -> number of samples
            "-min", str(fmin),                     # -min / -max -> frequency range
            "-max", str(fmax),
            "-abs"]                                # .abs -> output absolute ell values

    # run gpell and catch stdout
    try:
        proc = subprocess.run(args,
                              input=cmd_text,
                              text=True,
                              capture_output=True,
                              check=True
                              )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"gpell failed (returncode {e.returncode}):\n{e.stderr}") from e

    out = proc.stdout

    # parse gpell output and extract frequencies and ellipticity values
    data = np.genfromtxt(StringIO(out), comments="#", invalid_raise=False)
    freqs, ell = data[:, 0], data[:, 1]

    # resample theoretical ellipticity curve at frequencies of the observed HVSR
    ellipticity = np.interp(measured_frequencies, freqs, ell,
                        left=ell[0], right=ell[-1])
    return ellipticity
