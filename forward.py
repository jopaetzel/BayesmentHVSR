'''
Jonas Pätzel 

function definitions for Rayleigh-wave ellipticity calculation using disba and Geopsy-gpell
'''

import numpy as np
from bayesbay.discretization import Voronoi1D
from disba import Ellipticity


def vp_brocher(vS: np.ndarray | float) -> np.ndarray | float:

    """
    Compute empirical P-wave velocity (vP) as a function of S-wave velocity (vS),
    based on Brocher (2005): "Empirical Relations between Elastic Wavespeeds and Density
    in the Earth’s Crust".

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
    """
    Compute empirical density (ρ) as a function of P-wave velocity (vP),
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


def disba_forward(state: bayesbay.ParameterSpaceState, measured_frequencies: np.ndarray) -> np.ndarray:
    '''
    Computes Rayleigh-wave ellipticity for given velocity model using disba (Luu 2024)

    Parameters
    ----------
    state : bayesbay state
        parameter space state
    measured_frequencies : np.array
        frequencies of observed HVSR

    Returns
    -------
    array
        theorectical ellipticity curve for passed model parameters

    '''
        
    # unpack parameter space state
    voronoi = state['voronoi']
    vs = voronoi['vs']
    vpvs = voronoi['vpvs']
    # vp = voronoi['vp']
    # rho = voronoi['rho']

    # vp = vp_brocher(vs)
    vp = vs*vpvs
    rho = rho_brocher(vp)

    # compute layer thicknesses
    d = Voronoi1D.compute_cell_extents(voronoi['discretization'])

    # build velocity model with [thickness, vP, vS, density] in correct units
    velocity_model = np.column_stack((d/1000, vp/1000, vs/1000, rho/1000))
    
    # compute ellipticity
    ell = Ellipticity(*velocity_model.T)
    periods=np.flip(1/measured_frequencies)
    rel = np.array(ell(periods, mode=0).ellipticity)
    if len(rel) != len(measured_frequencies):
        return np.full_like(measured_frequencies, np.nan)
    else:
        return np.flip(abs(rel))

def gpell_forward(state: bayesbay.ParameterSpaceState, measured_frequencies: np.ndarray, gpell_path: str) -> np.ndarray:
    '''
    Computes Rayleigh-wave ellipticity for given velocity model using disba (Luu 2024)

    Parameters
    ----------
    state : bayesbay state
        parameter space state
    measured_frequencies : np.array
        frequencies of observed HVSR
    gpell_path : str
        path to gpell .bin file, can be found by which gpell

    Returns
    -------
    ellipticity
        theorectical ellipticity curve for passed model parameters

    Raises
    ------
    RuntimeError
        errors by gpell command.

    '''
    import subprocess
    from io import StringIO
    
    # unpack parameter space state
    voronoi = state['voronoi']
    vs = voronoi['vs']
    vpvs = voronoi['vpvs']
    rho = voronoi['rho']

    # vp = voronoi['vp']
    # rho = voronoi['rho']

    # vp = vp_brocher(vs)
    vp = vpvs*vs
    # rho = rho_brocher(vp)

    # compute layer thicknesses
    d = Voronoi1D.compute_cell_extents(voronoi['discretization'])
    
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
            '-max', str(fmax),                     
            '-abs']                                # .abs -> output absolute ell values
                                
    # run gpell and catch stdout
    try:
        proc = subprocess.run(
            args,
            input=cmd_text,
            text=True,
            capture_output=True,
            check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"gpell failed (returncode {e.returncode}):\n{e.stderr}") from e
    
    out = proc.stdout
    
    # parse gpell output and extract frequencies and ellipticity values
    data = np.genfromtxt(StringIO(out), comments='#', invalid_raise=False)
    freqs, ell = data[:, 0], data[:, 1]
    
    # resample theoretical ellipticity curve at frequencies of the observed HVSR
    ellipticity = np.interp(measured_frequencies, freqs, ell,
                        left=ell[0], right=ell[-1])
    return ellipticity
