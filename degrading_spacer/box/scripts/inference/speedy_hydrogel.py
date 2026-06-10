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

\\beta_{0}: Reference connectivity of hydrogel network.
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
    # "G" if sigma is proportional to G, "w" if sigma is proportional to w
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
    const_law_fl = (0 if const_law == "NH_total" else 1 if const_law == "NH_swell_stretch" else 2
                    if const_law == "NH_stretch" else 3 if const_law == "NH_total_no_log" else 4)
    rho_w = 1000 # Density of water in kg/m^3
    rho_p = _params["phys"]["rho_p"] # Density of the solid polymer used to form the hydrogel
    nu = _params["phys"]["nu"] if "nu" in _params["phys"] else 0.5 # Poisson's ratio if we wish to specify differently
    mu_eff = np.nan # Effective chemical potential (difference between hydrogel and p-r fat)
    # Note that mu_eff is unknown and must be solved for

    # Initial conditions
    w_0, d_0, h_0 = tuple(_params["ics"]["dimensions"])
    a_0 = _params["ics"]["a_0"] if "a_0" in _params["ics"] else (d_0 + h_0) / 4
    beta_0 = _params["ics"]["beta_0"] # Initial connectivity of network
    zeta_0 = 0 # Initial state of degradation
    delta = _params["ics"]["delta"] # Initial separation of prostate and rectum (thickness of perirectal fat)
    phi_p0 = _params["ics"]["phi_p0"] # Initial polymer fraction.
    G_0 = _params["ics"]["G_d0"] * phi_p0 ** (1/3) # Initial shear modulus per unit hydrated volume
    K_0 = 0 if nu == 0.5 else G_0 * 2 * (1 + nu) / (1 - 2 * nu) / 3
    # lambda_ex_0 = np.nan # Elastic pre-strain. This is unknown and must be solved for.

    soln_df = pd.DataFrame()

    ### SOLVING ###
    lambda_x_guess, phi_p_guess = 1, phi_p0

    zeta_list = [zeta_0]
    lambda_x_list = []
    phi_p_list = []
    for n in range(N_time + 1):
        t = n * delta_t
        t_str = np.format_float_positional(float(t), precision=3, unique=False,
                                           fractional=False, trim='k')
        if _verbose:
            print(f"Time: {t_str}")
        zeta_old = zeta_list[-1]
        # Find current lambda_x and phi_p
        lambda_x, phi_p = calculate_lambda_phi_p(zeta_old, lambda_x_guess, phi_p_guess,
                                                  beta_0, r_deg, G_0, K_0, k_B, T, sigma_type, alpha,
                                                  mu_eff, chi_1, chi_2, v, w_0, phi_p0, const_law_fl)
        # Update initial guesses for next time
        lambda_x_guess, phi_p_guess = lambda_x, phi_p
        # Find next zeta and store
        zeta = calculate_zeta(zeta_old, lambda_x, phi_p, phi_p0, k, h, beta_0, r_deg,
                              G_0, K_0, k_B, T, v, chi_1, chi_2, const_law, delta_t)
        # If G has hit zero, we terminate the simulation as the hydrogel has lost
        # all material integrity (at some finite value of zeta)
        if G_tetra_PEG(zeta, beta_0, r_deg, G_0) < 0:
            break
        lambda_x_list.append(lambda_x)
        phi_p_list.append(phi_p)
        if n == 0:
            # The effective chemical potential
            dpsi_mix_dC = k_B * T * (np.log(1 - phi_p0) + phi_p0 +
                                     (chi_1 - chi_2) * phi_p0 ** 2 +
                                     2 * chi_2 * phi_p0 ** 3)
            mu_eff = - Pi(zeta_old, lambda_x, phi_p0, phi_p0, beta_0, r_deg, G_0, K_0, const_law) * v - dpsi_mix_dC
            # lambda_ex_0 = lambda_ex
        zeta_list.append(zeta)
    N = len(lambda_x_list)
    add_soln(soln_df, "t", np.linspace(0, (N - 1) * delta_t, N))
    add_soln(soln_df, "zeta", np.array(zeta_list[:-1]))
    add_soln(soln_df, "lambda_x", np.array(lambda_x_list))
    add_soln(soln_df, "phi_p", np.array(phi_p_list))
    postprocessing(soln_df, beta_0, r_deg, G_0, K_0, v, w_0, a_0, d_0, h_0, phi_p0, const_law, rho_w, rho_p)
    return soln_df


@njit
def beta(_zeta: float, _beta_0: float, _r_deg: float) -> float:
    """Calculates the connectivity given the current degradation state, _zeta.

    :param _zeta: The current state of degradation.
    :param _beta_0: The initial connectivity.
    :param _r_deg: The proportion of bonds that are cleavable.
    :return: The average connectivity of the network.
    """
    return _beta_0 * (1 - _r_deg + (1 - _zeta) * _r_deg)


@njit
def xi(_beta: float):
    """Finds the cycle rank in terms of beta.

    :param _beta: The average connectivity of the network.
    :return: The cycle rank, xi.
    """
    return (1/2 + (1/_beta - 3/4) ** (1/2)) * (3/2 - (1/_beta - 3/4) ** (1/2)) ** 3


@njit
def P_infinity(_beta: float):
    """Finds the density of elastically effective chains.

    :param _beta: The average connectivity of the network.
    :return: The density of elastically effective chains, P_infinity.
    """
    return - 1/2 + (1/_beta - 3/4) ** (1/2)


@njit
def G_tetra_PEG(_zeta: float, _beta_0: float, _r_deg: float, _G_0: float):
    """Returns the shear modulus for a specific tetra-PEG hydrogel.

    :param _zeta: The current degradation state.
    :param _beta_0: The initial connectivity of the network.
    :param _G_0: The initial shear modulus wrt to the hydrated, degraded state.
    :return: The shear modulus wrt to the hydrated, degraded state.
    """
    _beta = beta(_zeta, _beta_0, _r_deg)
    _xi = xi(_beta)
    _xi_0 = xi(_beta_0)
    return _G_0 * _xi / _xi_0


@njit
def dG_dzeta_tetra_PEG(_zeta: float, _beta_0: float, _r_deg: float, _G_0: float):
    """Returns the derivative of the shear modulus for a specific tetra-PEG
    hydrogel.

    :param _zeta: The current degradation state.
    :param _beta_0: The initial connectivity of the network.
    :param _r_deg: The proportion of cleavable cross-links.
    :param _G_0: The initial shear modulus.
    :return: The derivative of the shear modulus.
    """
    _beta = beta(_zeta, _beta_0, _r_deg)
    _xi_0 = xi(_beta_0)
    factor1 = - 2 * _G_0 * _beta_0 * _r_deg / _xi_0 / _beta ** 2
    factor2 = (3/2 - (1/_beta - 3/4) ** (1/2)) ** 2
    return factor1 * factor2


@njit
def f_tetra_PEG(_zeta: float, _beta_0: float, _r_deg: float):
    """Returns the mass loss ratio for a specific tetra-PEG hydrogel.

    :param _zeta: The current degradation state.
    :param _beta_0: The initial connectivity of the network.
    :param _r_deg: The proportion of cleavable cross-links.
    :return: The mass loss ratio.
    """
    _beta = beta(_zeta, _beta_0, _r_deg)
    _P_infinity = P_infinity(_beta)
    _P_infinity_0 = P_infinity(_beta_0)
    return (_P_infinity ** 4 - _P_infinity_0 ** 4) / (1 - _P_infinity_0 ** 4)


@njit
def df_dzeta_tetra_PEG(_zeta: float, _beta_0: float, _r_deg: float):
    """Returns the derivative of the mass loss ratio for a specific tetra-PEG
    hydrogel.

    :param _zeta: The current degradation state.
    :param _beta_0: The initial connectivity of the network.
    :param _r_deg: The proportion of cleavable cross-links.
    :return: The derivative of the mass loss ratio.
    """
    _beta = beta(_zeta, _beta_0, _r_deg)
    _P_infinity = P_infinity(_beta)
    _P_infinity_0 = P_infinity(_beta_0)
    factor1 = 2 * _beta_0 * _r_deg * _P_infinity ** 3
    factor2 = (1/_beta - 3/4) ** (-1/2)
    denominator = _beta ** 2 * (1 - _P_infinity_0 ** 4)
    return factor1 * factor2 / denominator


@njit
def Pi(_zeta: float, _lambda_x: float, _phi_p: float, _phi_p0: float,
       _beta_0: float, _r_deg: float, _G_0: float, _K_0: float, _const_law: str) -> float:
    """Calculates the current hydrostatic pressure.
    """
    _G = G_tetra_PEG(_zeta, _beta_0, _r_deg, _G_0)
    _K = _K_0 * _G / _G_0
    _f_vol = f_tetra_PEG(_zeta, _beta_0, _r_deg) * _phi_p0
    _J = (_phi_p0 - _f_vol) / _phi_p
    if _const_law == "NH_total":
        _Pi = _G * (1 - _f_vol) / _J * (_J / _lambda_x - 1)
    elif _const_law == "NH_swell_stretch":
        _Pi = _G * (1 - _f_vol) / _J * ((1 - _f_vol) ** (-2/3) * _J / _lambda_x - 1)
    elif _const_law == "NH_stretch":
        _Pi = _G * (1 - _f_vol) / (3 * _J ** (5/3)) * (_J / _lambda_x - _lambda_x ** 2) + _K * (_J / (1 - _f_vol) - 1)
    elif _const_law == "NH_total_no_log":
        _Pi = _G * (1 - _f_vol) / _lambda_x
    elif _const_law == "NH_swell_stretch_no_log":
        _Pi = _G * (1 - _f_vol) ** (1/3) / _lambda_x
    else:
        raise ValueError(f"Constitutive law '{_const_law}' not implemented.")
    return _Pi


@njit
def H(_zeta: float, _lambda_x: float, _phi_p: float, _phi_p0: float,
      _beta_0: float, _r_deg: float, _G_0: float, _K_0: float, _const_law: str) -> float:
    """Calculates part of the constitutive law, with \\psi_{mech} = G * (1-f) / 2 * H
    """
    _f_vol = f_tetra_PEG(_zeta, _beta_0, _r_deg) * _phi_p0
    _J = (_phi_p0 - _f_vol) / _phi_p
    _I_1 = _J ** (2/3) * (_lambda_x ** 2 + 2 * _J / _lambda_x)
    _I_3 = _J ** 2
    if _const_law == "NH_total":
        _H = _I_1 - 3 - np.log(_I_3)
    elif _const_law == "NH_swell_stretch":
        _H = (1 - _f_vol) ** (-2/3) * (_I_1 - 3) - np.log(_I_3 / (1 - _f_vol) ** 2)
    elif _const_law == "NH_stretch":
        _H = _I_1 / _I_3 ** (1/3) - 3 + _K_0 / _G_0 * (_I_3 ** (1/2) / (1 - _f_vol) - 1) ** 2
    elif _const_law == "NH_total_no_log":
        _H = _I_1 - 3
    elif _const_law == "NH_swell_stretch_no_log":
        _H = (1 - _f_vol) ** (-2/3) * (_I_1 - 3)
    else:
        raise ValueError(f"Constitutive law '{_const_law}' not implemented.")
    return _H


@njit
def omega_c(_zeta: float, _k: float, _h: float) -> float:
    """Calculates the first-order kinetic contribution to the driving force.

    :return: The first-order kinetic contribution to the driving force.
    """
    return _k * _h * (1 - _zeta)


@njit
def omega_f(_zeta: float, _lambda_x: float, _phi_p: float, _phi_p0: float, _beta_0: float, _r_deg: float,
            _G_0: float, _K_0: float, _k_B: float, _T: float, _v: float, _chi_1: float, _chi_2: float, _k: float,
            _const_law: str) -> float:
    """Calculates the coupled effects due to polymer mass loss to the driving
    force.

    :return: The coupled effects due to polymer mass loss to the driving force.
    """
    _G = G_tetra_PEG(_zeta, _beta_0, _r_deg, _G_0)
    _f_vol = f_tetra_PEG(_zeta, _beta_0, _r_deg) * _phi_p0
    _J = (_phi_p0 - _f_vol) / _phi_p
    _I_1 = _J ** (2/3) * (_lambda_x ** 2 + 2 * _J / _lambda_x)
    term1 = Pi(_zeta, _lambda_x, _phi_p, _phi_p0, _beta_0, _r_deg, _G_0, _K_0, _const_law)
    term2 = _G * H(_zeta, _lambda_x, _phi_p, _phi_p0, _beta_0, _r_deg, _G_0, _K_0, _const_law) / 2
    if _const_law == "NH_total":
        term3 = - _G * (1 - _f_vol) / (3 * _J) * (_I_1 - 3)
    elif _const_law == "NH_swell_stretch":
        term3 = - _G / (1 - _f_vol) / (3 * _J) * (_J - 1 - _f_vol) * ((1 - _f_vol) ** (1/3) * _I_1 - 3)
    elif _const_law == "NH_stretch":
        term3 = 0
    elif _const_law == "NH_total_no_log":
        term3 = - _G * (1 - _f_vol) / (3 * _J) * _I_1
    elif _const_law == "NH_swell_stretch_no_log":
        term3 = - _G / (1 - _f_vol) / (3 * _J) * (_J - 1 - _f_vol) * ((1 - _f_vol) ** (1/3) * _I_1)
    else:
        raise ValueError(f"Constitutive law '{_const_law}' not implemented.")
    term4a = - _k_B * _T / _v * (1 - _phi_p)
    term4b = 1 - _chi_1 * (1 - _phi_p) - 2 * _chi_2 * _phi_p * (1 - _phi_p)
    f_prime = df_dzeta_tetra_PEG(_zeta, _beta_0, _r_deg) * _phi_p0
    return _k * (term1 + term2 + term3 + term4a * term4b) * f_prime


@njit
def omega_g(_zeta: float, _lambda_x: float, _phi_p: float, _phi_p0: float,
            _beta_0: float, _r_deg: float, _G_0: float, _K_0: float, _k: float, _const_law: str) -> float:
    """Calculates the coupled effects to the driving force due to change in network
    structure, independent of mass loss.

    :return: The coupled effects due to change in network structure to the driving force.
    """
    _dG_dzeta = dG_dzeta_tetra_PEG(_zeta, _beta_0, _r_deg, _G_0)
    _f_vol = f_tetra_PEG(_zeta, _beta_0, _r_deg) * _phi_p0
    _H = H(_zeta, _lambda_x, _phi_p, _phi_p0, _beta_0, _r_deg, _G_0, _K_0, _const_law)
    return - _k * _dG_dzeta * _H * (1 - _f_vol) / 2


@cfunc(sig)
def func_lambda_phi_p(args, n, x, fvec, iflag):
    """The equation for the simultaneous equations needed to determine the
    stretch, lambda_x, and the polymer fraction, phi_p, at the current
    timepoint (so func_lambda_phi_p == 0).

    :param args: User args.
    :param m: Number of function values.
    :param n: Number of unknowns.
    :param x: Pointer to current vars.
    :param fvec: Pointer to residual output buffer.
    :param iflag: Integer pointer value.
    :return: An np.ndarray for the solution of the equations.
    """
    _lambda_x, _phi_p = x[0], x[1]
    _sigma_type, _alpha = args[0], args[1]
    _G, _K, _f_vol, _mu_eff = args[2], args[3], args[4], args[5]
    _k_B_T, _chi_1, _chi_2 = args[6], args[7], args[8]
    _v, _w_0, _phi_p0, _const_law = args[9], args[10], args[11], args[12]
    _J = (_phi_p0 - _f_vol) / _phi_p
    if _sigma_type == 0.0:
        _sigma = _alpha
    elif _sigma_type == 1.0:
        _sigma = _alpha * _G
    elif _sigma_type == 2.0:
        _w = _lambda_x * _w_0
        _sigma = _alpha * _w
    _inner = _lambda_x ** 2 - _J / _lambda_x
    if _const_law == 0.0:
        fvec[0] = (1 - _f_vol) / _J * _inner - _sigma / _G
        _Pi_div_G = (1 - _f_vol) / _J * (_J / _lambda_x - 1)
    elif _const_law == 1.0:
        fvec[0] = (1 - _f_vol) ** (1/3) / _J * _inner - _sigma / _G
        _Pi_div_G = (1 - _f_vol) / _J * ((1 - _f_vol) ** (-2/3) * _J / _lambda_x - 1)
    elif _const_law == 2.0:
        fvec[0] = (1 - _f_vol) / _J ** (5/3) * _inner - _sigma / _G
        _Pi_div_G = ((1 - _f_vol) / (3 * _J ** (5/3)) * (_J / _lambda_x - _lambda_x ** 2) +
                     _K / _G * (_J / (1 - _f_vol) - 1))
    elif _const_law == 3.0:
        fvec[0] = (1 - _f_vol) / _J * _inner - _sigma / _G
        _Pi_div_G = (1 - _f_vol) / _lambda_x
    elif _const_law == 4.0:
        fvec[0] = (1 - _f_vol) ** (1/3) / _J * _inner - _sigma / _G
        _Pi_div_G = (1 - _f_vol) ** (1/3) / _lambda_x
    if not np.isnan(_mu_eff):
        fvec[1] = (_k_B_T / _v / _G * (np.log(1 - _phi_p) + _phi_p + (_chi_1 - _chi_2) * _phi_p ** 2 + 2 * _chi_2 * _phi_p ** 3)
                   + _Pi_div_G + _mu_eff / _v / _G)
    else:
        fvec[1] = _phi_p - _phi_p0


def calculate_lambda_phi_p(_zeta: float, _lambda_x_guess: float, _phi_p_guess: float,
                         _beta_0: float, _r_deg: float, _G_0: float, _K_0: float, _k_B: float, _T: float,
                         _sigma_type: float, _alpha: float, _mu_eff: float,
                         _chi_1: float, _chi_2: float, _v: float, _w_0: float,
                         _phi_p0: float, _const_law: float):
    """Calculates the current values of lambda_ex and phi_p given the
    current value of zeta.

    :return: A tuple for the current values of lambda_ex and phi_p.
    """
    _k_B_T = _k_B * _T
    _G = G_tetra_PEG(_zeta, _beta_0, _r_deg, _G_0)
    _K = _K_0 / _G_0 * _G
    _f_vol = f_tetra_PEG(_zeta, _beta_0, _r_deg) * _phi_p0
    guess = np.array([_lambda_x_guess, _phi_p_guess], dtype=np.float64)
    args_list = [_sigma_type, _alpha, _G, _K, _f_vol, _mu_eff,
                 _k_B_T, _chi_1, _chi_2, _v, _w_0, _phi_p0, _const_law]
    soln = hybrd(func_lambda_phi_p.address, guess, udata=np.array(args_list, dtype=np.float64))[0]
    return float(soln[0]), float(soln[1])


@njit
def calculate_zeta(_zeta_old: float, _lambda_x_old: float, _phi_p_old: float, _phi_p0: float,
                   _k: float, _h: float, _beta_0: float, _r_deg: float, _G_0: float, _K_0: float, _k_B: float,
                   _T: float, _v: float, _chi_1: float, _chi_2: float,
                   _const_law: str, _delta_t: float):
    """Given the values of _zeta, _lambda_ex and _phi_p at the previous timepoint,
    calculates the value of _zeta at the current timepoint using an explicit time
    integration scheme.

    :return: The degradation state at the current timepoint.
    """
    _omega_c = omega_c(_zeta_old, _k, _h)
    _omega_f = omega_f(_zeta_old, _lambda_x_old, _phi_p_old, _phi_p0, _beta_0, _r_deg,
                       _G_0, _K_0, _k_B, _T, _v, _chi_1, _chi_2, _k, _const_law)
    _omega_g = omega_g(_zeta_old, _lambda_x_old, _phi_p_old, _phi_p0, _beta_0, _r_deg,
                       _G_0, _K_0, _k, _const_law)
    _omega = _omega_c + _omega_f + _omega_g
    return _zeta_old + _delta_t * _omega


def add_soln(soln_df: pd.DataFrame, name: str, arr: np.ndarray):
    """Adds a solution to the solution df.

    :param soln_df: The dataframe containing solutions.
    :param name: The name of the output.
    :param arr: The solution.
    """
    soln_df[name] = arr


def postprocessing(soln_df: pd.DataFrame, _beta_0: float, _r_deg: float, _G_0: float, _K_0: float, _v: float,
                   _w_0: float, _a_0: float, _d_0: float, _h_0: float, _phi_p0: float, _const_law: str,
                   rho_w: float, rho_p: float):
    """Calculates additional outputs that can be evaluated from zeta, lambda_ex
    and phi_p.
    """
    zeta = soln_df["zeta"].to_numpy()
    lambda_x = soln_df["lambda_x"].to_numpy()
    phi_p = soln_df["phi_p"].to_numpy()
    # Shear modulus
    add_soln(soln_df, "G", G_tetra_PEG(zeta, _beta_0, _r_deg, _G_0))
    # Hydrostatic pressure
    add_soln(soln_df, "Pi", Pi(zeta, lambda_x, phi_p, _phi_p0, _beta_0, _r_deg,
                                     _G_0, _K_0, _const_law))
    # Volume loss ratio
    add_soln(soln_df, "f_vol", f_tetra_PEG(zeta, _beta_0, _r_deg) * _phi_p0)
    # Concentration of water
    add_soln(soln_df, "C", (_phi_p0 - soln_df["f_vol"]) / _v * (1 / phi_p - 1))
    # Swelling ratio
    add_soln(soln_df, "Q", 1 / phi_p)
    # Jacobian of deformation gradient tensor
    add_soln(soln_df, "J", _phi_p0 - soln_df["f_vol"] + _v * soln_df["C"])
    _inner = lambda_x ** 2 - soln_df["J"] / lambda_x
    if _const_law == "NH_total" or _const_law == "NH_total_no_log":
        _sigma = soln_df["G"] * (1 - soln_df["f_vol"]) / soln_df["J"] * _inner
    elif _const_law == "NH_swell_stretch" or _const_law == "NH_swell_stretch_no_log":
        _sigma = soln_df["G"] * (1 - soln_df["f_vol"]) ** (1/3) / soln_df["J"] * _inner
    elif _const_law == "NH_stretch":
        _sigma = soln_df["G"] * (1 - soln_df["f_vol"]) / soln_df["J"] ** (5/3) * _inner
    else:
        raise ValueError(f"Constitutive law '{_const_law}' not implemented.")
    add_soln(soln_df, "sigma", _sigma)
    # Effective shear modulus
    add_soln(soln_df, "G_s", _sigma / _inner * soln_df["J"] ** (2/3))
    # Evolution of dimensions of cuboid
    add_soln(soln_df, "w", _w_0 * lambda_x)
    add_soln(soln_df, "a", _a_0 * (soln_df["J"] / lambda_x) ** (- 1 / 2))
    add_soln(soln_df, "d", _d_0 * (soln_df["J"] / lambda_x) ** (- 1 / 2))
    add_soln(soln_df, "h", _h_0 * (soln_df["J"] / lambda_x) ** (- 1 / 2))
    # Evolution of mass
    rho = rho_w * (1 - phi_p) + rho_p * phi_p
    add_soln(soln_df, "m", np.pi * _a_0 ** 2 * _w_0 * soln_df["J"] * rho)
