"""This file solves a coupled problem for a degrading hydrogel (with time-dependence
only) for the x-component of the elastic stretch, lambda_ex, the polymer fraction,
phi_p and the degradation state, zeta. This follows the framework from the following
paper by Pan and Brassart (2022): https://doi.org/10.1016/j.jmps.2022.105016

The system is as follows:

G(\\zeta)\\phi_p^{1/3}\\left[(\\lambda_x^e)^2 - \\frac{1}{\\lambda_x^e}\\right] = \\sigma^{+},
k_B T\\left[\\log{(1-\\phi_p)}+\\phi_p+\\chi\\phi_p^{2}\\right] + \\frac{G(\\zeta)\\phi_p^{1/3}}{\\lambda_x^e}v = 0,
\\frac{d\\zeta}{dt} = k'(1-\\zeta) + \\omega_{f}\\left(f(\\zeta), G(\\zeta), \\lambda_x^e, \\phi_p\\right) +
                      \\omega_{g}\\left(f(\\zeta), G(\\zeta), \\lambda_x^e, \\phi_p\\right),

where G (shear modulus) and f (mass loss fraction) are given functions of \\zeta
(to be passed in by the user) and \\omega_{f}, \\omega_{g} are given functions of the
variables and their derivatives w.r.t. \\zeta. Everything else is a constant.

\\sigma^{+}: Applied stress on the right boundary (can be time-dependent).
k_B: Boltzmann constant.
T: Temperature (assumed constant).
\\chi: Interaction parameter (can have linear dependence on \\phi_p).
v: Volume of one molecule of water.
k': First-order rate constant for \\zeta. Controls rate of degradation.

G and f have the following additional parameters embedded into their definitions:

\\rho_{0}: Reference connectivity of hydrogel network.
r_{\\mathrm{deg}}: Proportion of inter-PEG bonds that are cleavable.
G_{0}: Initial/reference shear modulus.

Spatial parameters passed to the network are w_0, h_0 and d_0 --- the initial width,
height and depth of the hydrogel spacer.

In this file, we use JIT compilation for quick solving.
"""

import numpy as np
import pandas as pd
from numba import njit, cfunc
from cminpack_numba import hybrd
from numba.types import CPointer, float64, int32, void

# Explicit numba signature:
# void(double* args, int32 n, double* x, double* fvec, int32* iflag)
sig = void(
    CPointer(float64),  # args -> double* (user args)
    int32,              # n (number of variables)
    CPointer(float64),  # x -> double* (initial guess)
    CPointer(float64),  # fvec -> double* (equations)
    CPointer(int32)     # iflag (often passed as pointer to int)
)


def solve_hydrogel(_params: dict, _verbose: bool = False) -> pd.DataFrame:
    """Solves the time-dependent ODE.

    :param _params: Parameters for the system from a .json file.
    :param _verbose: Whether we print or not.
    :return: The solutions in a pandas DataFrame.
    """

    ### PARAMETER SET-UP ###

    # Type of hydrogel
    hydrogel_type = _params["type"]

    # Computational parameters
    delta_t = _params["comp"]["delta_t"] # measured in days
    N_time = _params["comp"]["N_time"]

    # Physical parameters
    # Below parameter is a string. "const" if sigma is constant,
    # "G" if sigma is proportional to G, "w" if sigma is proportional to w - w_0
    sigma_type_str = _params["phys"]["sigma_plus"][0]
    sigma_type = 0 if sigma_type_str == "const" else 1 if sigma_type_str == "G" else 2
    # fixed stress vs stress prop to G vs stress prop to displacement
    alpha = _params["phys"]["sigma_plus"][1]
    k_B = 1.38e-23 # Boltzmann constant
    T = _params["phys"]["T"] # Temperature
    chi_1, chi_2 = tuple(_params["phys"]["chi"]) # Interaction parameter
    v = 3.00e-29 # Volume of 1 molecule of water
    k = _params["phys"]["k"] # First-order degradation rate
    h = _params["phys"]["h"] # This multiplies with k to give the first-order degradation rate
    r_deg = _params["phys"]["r_deg"] # Proportion of inter-PEG bonds which are cleavable
    const_law = _params["phys"]["const_law"] # String representing which constitutive law we use
    mu_eff = _params["phys"]["mu_eff"] # Effective chemical potential (difference between hydrogel and p-r fat)

    # Initial conditions
    w_0, d_0, h_0 = tuple(_params["ics"]["dimensions"])
    rho_0 = _params["ics"]["rho_0"] # Initial connectivity of network
    zeta_0 = 0 # Initial state of degradation
    G_0 = _params["ics"]["G_0"] # Initial shear modulus
    delta = _params["ics"]["delta"] # Initial separation of prostate and rectum (thickness of perirectal fat)
    phi_p0 = np.nan # Initial polymer fraction. This is unknown and must be solved for.
    lambda_ex_0 = np.nan # Elastic pre-strain. This is unknown and must be solved for.

    soln_df = pd.DataFrame()

    ### SOLVING ###
    lambda_ex_guess, phi_p_guess = 1, 0.99

    zeta_list = [zeta_0]
    lambda_ex_list = []
    phi_p_list = []
    for n in range(N_time + 1):
        t = n * delta_t
        t_str = np.format_float_positional(float(t), precision=3, unique=False,
                                           fractional=False, trim='k')
        if _verbose:
            print(f"Time: {t_str}")
        zeta_old = zeta_list[-1]
        # Find current lambda_ex and phi_p
        lambda_ex, phi_p = calculate_lambda_phi_p(zeta_old, lambda_ex_guess, phi_p_guess,
                                              rho_0, r_deg, G_0, k_B, T, sigma_type, alpha,
                                              mu_eff, chi_1, chi_2, v, w_0, delta, phi_p0, lambda_ex_0)
        # Update initial guesses for next time
        lambda_ex_guess, phi_p_guess = lambda_ex, phi_p
        # Find next zeta and store
        zeta = calculate_zeta(zeta_old, lambda_ex, phi_p, k, h, rho_0, r_deg, G_0,
                              k_B, T, v, chi_1, chi_2, const_law, delta_t)
        # If G has hit zero, we terminate the simulation as the hydrogel has lost
        # all material integrity (at some finite value of zeta)
        if G_tetra_PEG(zeta, rho_0, r_deg, G_0) < 0:
            break
        lambda_ex_list.append(lambda_ex)
        phi_p_list.append(phi_p)
        if n == 0:
            # The initial polymer fraction and initial (virtual) elastic strain
            phi_p0 = phi_p
            lambda_ex_0 = lambda_ex
        zeta_list.append(zeta)
    N = len(lambda_ex_list)
    add_soln(soln_df, "t", np.linspace(0, (N - 1) * delta_t, N))
    add_soln(soln_df, "zeta", np.array(zeta_list[:-1]))
    add_soln(soln_df, "lambda_ex", np.array(lambda_ex_list))
    add_soln(soln_df, "phi_p", np.array(phi_p_list))
    postprocessing(soln_df, rho_0, r_deg, G_0, v, w_0, d_0, h_0, phi_p0, lambda_ex_0)
    return soln_df


@njit
def rho(_zeta: float, _rho_0: float, _r_deg: float) -> float:
    """Calculates the connectivity given the current degradation state, _zeta.

    :param _zeta: The current state of degradation.
    :param _rho_0: The initial connectivity.
    :param _r_deg: The proportion of bonds that are cleavable.
    :return: The average connectivity of the network.
    """
    return _rho_0 * (1 - _r_deg + (1 - _zeta) * _r_deg)


@njit
def xi(_rho: float):
    """Finds the cycle rank in terms of rho.

    :param _rho: The average connectivity of the network.
    :return: The cycle rank, xi.
    """
    return (1/2 + (1/_rho - 3/4) ** (1/2)) * (3/2 - (1/_rho - 3/4) ** (1/2)) ** 3


@njit
def P_infinity(_rho: float):
    """Finds the density of elastically effective chains.

    :param _rho: The average connectivity of the network.
    :return: The density of elastically effective chains, P_infinity.
    """
    return - 1/2 + (1/_rho - 3/4) ** (1/2)


@njit
def G_tetra_PEG(_zeta: float, _rho_0: float, _r_deg: float, _G_0: float):
    """Returns the shear modulus for a specific tetra-PEG hydrogel. Overrides
    the parent class method.

    :param _zeta: The current degradation state.
    :param _rho_0: The initial connectivity of the network.
    :param _G_0: The initial shear modulus.
    :return: The shear modulus.
    """
    _rho = rho(_zeta, _rho_0, _r_deg)
    _xi = xi(_rho)
    _xi_0 = xi(_rho_0)
    return _G_0 * _xi / _xi_0


@njit
def dG_dzeta_tetra_PEG(_zeta: float, _rho_0: float, _r_deg: float, _G_0: float):
    """Returns the derivative of the shear modulus for a specific tetra-PEG
    hydrogel. Overrides the parent class method.

    :param _zeta: The current degradation state.
    :param _rho_0: The initial connectivity of the network.
    :param _r_deg: The proportion of cleavable cross-links.
    :param _G_0: The initial shear modulus.
    :return: The derivative of the shear modulus.
    """
    _rho = rho(_zeta, _rho_0, _r_deg)
    _xi_0 = xi(_rho_0)
    factor1 = - 2 * _G_0 * _rho_0 * _r_deg / _xi_0 / _rho ** 2
    factor2 = (3/2 - (1/_rho - 3/4) ** (1/2)) ** 2
    return factor1 * factor2


@njit
def f_tetra_PEG(_zeta: float, _rho_0: float, _r_deg: float):
    """Returns the mass loss ratio for a specific tetra-PEG hydrogel. Overrides
    the parent class method.

    :param _zeta: The current degradation state.
    :param _rho_0: The initial connectivity of the network.
    :param _r_deg: The proportion of cleavable cross-links.
    :return: The mass loss ratio.
    """
    _rho = rho(_zeta, _rho_0, _r_deg)
    _P_infinity = P_infinity(_rho)
    _P_infinity_0 = P_infinity(_rho_0)
    return (_P_infinity ** 4 - _P_infinity_0 ** 4) / (1 - _P_infinity_0 ** 4)


@njit
def df_dzeta_tetra_PEG(_zeta: float, _rho_0: float, _r_deg: float):
    """Returns the derivative of the mass loss ratio for a specific tetra-PEG
    hydrogel. Overrides the parent class method.

    :param _zeta: The current degradation state.
    :param _rho_0: The initial connectivity of the network.
    :param _r_deg: The proportion of cleavable cross-links.
    :return: The derivative of the mass loss ratio.
    """
    _rho = rho(_zeta, _rho_0, _r_deg)
    _P_infinity = P_infinity(_rho)
    _P_infinity_0 = P_infinity(_rho_0)
    factor1 = 2 * _rho_0 * _r_deg * _P_infinity ** 3
    factor2 = (1/_rho - 3/4) ** (-1/2)
    denominator = _rho ** 2 * (1 - _P_infinity_0 ** 4)
    return factor1 * factor2 / denominator


@njit
def Pi(_zeta: float, _lambda_ex: float, _phi_p: float,
       _rho_0: float, _r_deg: float, _G_0: float, _const_law: str):
    """Calculates the current hydrostatic pressure.
    """
    if _const_law == "NH":
        _Pi = G_tetra_PEG(_zeta, _rho_0, _r_deg, _G_0) * _phi_p ** (1 / 3) / _lambda_ex
    else:
        raise ValueError(f"Constitutive law '{_const_law}' not implemented.")
    return _Pi


@njit
def omega_c(_zeta: float, _k: float, _h: float) -> float:
    """Calculates the first-order kinetic contribution to the driving force.

    :return: The first-order kinetic contribution to the driving force.
    """
    return _k * _h * (1 - _zeta)


@njit
def omega_f(_zeta: float, _lambda_ex: float, _phi_p: float, _rho_0: float, _r_deg: float,
            _G_0: float, _k_B: float, _T: float, _v: float, _chi_1: float, _chi_2: float,
            _k: float, _const_law: str) -> float:
    """Calculates the coupled effects due to polymer mass loss to the driving
    force.

    :return: The coupled effects due to polymer mass loss to the driving force.
    """
    term1 = Pi(_zeta, _lambda_ex, _phi_p, _rho_0, _r_deg, _G_0, _const_law)
    if _const_law == 'NH':
        term2 = G_tetra_PEG(_zeta, _rho_0, _r_deg, _G_0) / (6 * _phi_p) * (_lambda_ex ** 2 + 2 / _lambda_ex - 9)
    else:
        raise ValueError(f"Constitutive law {_const_law} not implemented")
    term3a = - _k_B * _T / _v * (1 - _phi_p)
    term3b = 1 - _chi_1 * (1 - _phi_p) - 2 * _chi_2 * _phi_p * (1 - _phi_p)
    f_prime = df_dzeta_tetra_PEG(_zeta, _rho_0, _r_deg)
    return _k * (term1 + term2 + term3a * term3b) * f_prime


@njit
def omega_g(_zeta: float, _lambda_ex: float, _phi_p: float,
            _rho_0: float, _r_deg: float, _G_0: float,
            _k: float, _const_law: str) -> float:
    """Calculates the coupled effects to the driving force due to change in network
    structure, independent of mass loss.

    :return: The coupled effects due to change in network structure to the driving force.
    """
    if _const_law == 'NH':
        inner = _lambda_ex ** 2 + 2 / _lambda_ex
        term1 = (G_tetra_PEG(_zeta, _rho_0, _r_deg, _G_0) / 2 * inner *
                 (1 - _phi_p) * df_dzeta_tetra_PEG(_zeta, _rho_0, _r_deg))
        term2 = (- (1 - f_tetra_PEG(_zeta, _rho_0, _r_deg)) * dG_dzeta_tetra_PEG(_zeta, _rho_0, _r_deg, _G_0)
                 / (2 * _phi_p) * (inner - 3))
    else:
        raise ValueError(f"Constitutive law '{_const_law}' not implemented.")
    return _k * (term1 + term2)


@cfunc(sig)
def func_lambda_phi_p(args, n, x, fvec, iflag):
    """The equation for the simultaneous equations needed to determine the
    stretch, lambda_ex, and the polymer fraction, phi_p, at the current
    timepoint (so func_lambda_phi_p == 0).

    :param args: User args.
    :param m: Number of function values.
    :param n: Number of unknowns.
    :param x: Pointer to current vars.
    :param fvec: Pointer to residual output buffer.
    :param iflag: Integer pointer value.
    :return: An np.ndarray for the solution of the equations.
    """
    _lambda_ex, _phi_p = x[0], x[1]
    _sigma_type, _alpha = args[0], args[1]
    _G, _f, _mu_eff = args[2], args[3], args[4]
    _k_B_T, _chi_1, _chi_2 = args[5], args[6], args[7]
    _v, _w_0, _delta, _phi_p0, _lambda_ex_0 = args[8], args[9], args[10], args[11], args[12]
    if _sigma_type == 0.0:
        _sigma = _alpha
    elif _sigma_type == 1.0:
        _sigma = _alpha * _G
    elif _sigma_type == 2.0:
        if np.isnan(_phi_p0):
            _w = _w_0 # the initial width
        else:
            _w = (_phi_p0 * (1 - _f) / _phi_p) ** (1/3) * _lambda_ex / _lambda_ex_0 * _w_0
        _sigma = _alpha * _w
    fvec[0] = _phi_p ** (1 / 3) * (_lambda_ex ** 2 - 1 / _lambda_ex) - _sigma / _G
    fvec[1] = (_k_B_T / _v / _G * (np.log(1 - _phi_p) + _phi_p + (_chi_1 - _chi_2) * _phi_p ** 2 + 2 * _chi_2 * _phi_p ** 3)
               + _phi_p ** (1 / 3) / _lambda_ex + _mu_eff / _v / _G)


def calculate_lambda_phi_p(_zeta: float, _lambda_ex_guess: float, _phi_p_guess: float,
                         _rho_0: float, _r_deg: float, _G_0: float, _k_B: float, _T: float,
                         _sigma_type: str, _alpha: float, _mu_eff: float,
                         _chi_1: float, _chi_2: float, _v: float, _w_0: float,
                         _delta: float, _phi_p0: float, _lambda_ex_0: float):
    """Calculates the current values of lambda_ex and phi_p given the
    current value of zeta.

    :return: A tuple for the current values of lambda_ex and phi_p.
    """
    _k_B_T = _k_B * _T
    _G = G_tetra_PEG(_zeta, _rho_0, _r_deg, _G_0)
    _f = f_tetra_PEG(_zeta, _rho_0, _r_deg)
    guess = np.array([_lambda_ex_guess, _phi_p_guess], dtype=np.float64)
    args_list = [_sigma_type, _alpha, _G, _f, _mu_eff,
                 _k_B_T, _chi_1, _chi_2, _v, _w_0, _delta, _phi_p0, _lambda_ex_0]
    soln = hybrd(func_lambda_phi_p.address, guess, udata=np.array(args_list, dtype=np.float64))[0]
    return float(soln[0]), float(soln[1])


@njit
def calculate_zeta(_zeta_old: float, _lambda_ex_old: float, _phi_p_old: float,
                   _k: float, _h: float, _rho_0: float, _r_deg: float, _G_0: float, _k_B: float,
                   _T: float, _v: float, _chi_1: float, _chi_2: float,
                   _const_law: str, _delta_t: float):
    """Given the values of _zeta, _lambda_ex and _phi_p at the previous timepoint,
    calculates the value of _zeta at the current timepoint using an explicit time
    integration scheme.

    :return: The degradation state at the current timepoint.
    """
    _omega_c = omega_c(_zeta_old, _k, _h)
    _omega_f = omega_f(_zeta_old, _lambda_ex_old, _phi_p_old, _rho_0, _r_deg,
                       _G_0, _k_B, _T, _v, _chi_1, _chi_2, _k, _const_law)
    _omega_g = omega_g(_zeta_old, _lambda_ex_old, _phi_p_old, _rho_0, _r_deg,
                       _G_0, _k, _const_law)
    _omega = _omega_c + _omega_f + _omega_g
    return _zeta_old + _delta_t * _omega


def add_soln(soln_df: pd.DataFrame, name: str, arr: np.ndarray):
    """Adds a solution to the solution df.

    :param soln_df: The dataframe containing solutions.
    :param name: The name of the output.
    :param arr: The solution.
    """
    soln_df[name] = arr


def postprocessing(soln_df: pd.DataFrame, _rho_0: float, _r_deg: float, _G_0: float, _v: float,
                   _w_0: float, _d_0: float, _h_0: float, _phi_p0: float, _lambda_ex_0: float):
    """Calculates additional outputs that can be evaluated from zeta, lambda_ex
    and phi_p.
    """
    zeta = soln_df["zeta"].to_numpy()
    lambda_ex = soln_df["lambda_ex"].to_numpy()
    phi_p = soln_df["phi_p"].to_numpy()
    # True elastic stretch
    add_soln(soln_df, "lambda_ex_hat", lambda_ex / _lambda_ex_0)
    # Shear modulus
    add_soln(soln_df, "G", G_tetra_PEG(zeta, _rho_0, _r_deg, _G_0))
    # Effective shear modulus
    add_soln(soln_df, "G_s", soln_df["G"] * phi_p ** (1 / 3))
    # Volume loss ratio
    add_soln(soln_df, "f_vol", f_tetra_PEG(zeta, _rho_0, _r_deg) * _phi_p0)
    # Concentration of water
    add_soln(soln_df, "C", (_phi_p0 - soln_df["f_vol"]) / _v * (1 / phi_p - 1))
    # Swelling ratio
    add_soln(soln_df, "Q", 1 / phi_p)
    # Jacobian of deformation gradient tensor
    add_soln(soln_df, "J", _phi_p0 - soln_df["f_vol"] + _v * soln_df["C"])
    # Evolution of dimensions of cuboid
    add_soln(soln_df, "w", _w_0 * soln_df["J"] ** (1 / 3) * lambda_ex / _lambda_ex_0)
    add_soln(soln_df, "d", _d_0 * soln_df["J"] ** (1 / 3) * (lambda_ex / _lambda_ex_0) ** (- 1 / 2))
    add_soln(soln_df, "h", _h_0 * soln_df["J"] ** (1 / 3) * (lambda_ex / _lambda_ex_0) ** (- 1 / 2))
    # Evolution of stress (should return sigma_plus if sigma is constant)
    add_soln(soln_df, "sigma", soln_df["G"] * phi_p ** (1 / 3) * (lambda_ex ** 2 - 1 / lambda_ex))
