"""This class solves a coupled problem for a degrading hydrogel (with time-dependence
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
"""

import os

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import scipy.optimize as so

mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams.update({'font.size': 18})
plt.rcParams['text.usetex'] = True


class Hydrogel:
    """Class to represent a cuboidal hydrogel spacer degrading over time.
    """

    def __init__(self, _params: dict, _middle_path: str, _saving: bool):
        """Initialiser method.

        :param _params: Parameters for the system from a .json file.
        :param _middle_path: The path to the output folder.
        :param _saving: Whether we save data or not.
        """

        # Computational parameters
        self.delta_t = _params["comp"]["delta_t"] # measured in days
        self.N_time = _params["comp"]["N_time"]

        # Physical parameters
        # Below parameter is a string. "const" if sigma is constant,
        # "G" if sigma is proportional to G, "w" if sigma is proportional to w - w_0
        self.sigma_type = _params["phys"]["sigma_plus"][0]
        # fixed stress vs stress prop to G vs stress prop to displacement
        self.alpha = _params["phys"]["sigma_plus"][1]
        self.k_B = 1.38e-23 # Boltzmann constant
        self.T = _params["phys"]["T"] # Temperature
        self.chi_1, self.chi_2 = tuple(_params["phys"]["chi"]) # Interaction parameter
        self.v = 3.00e-29 # Volume of 1 molecule of water
        self.k = _params["phys"]["k"] # First-order degradation rate
        self.h = _params["phys"]["h"] # This multiplies with k to give the first-order degradation rate
        self.r_deg = _params["phys"]["r_deg"] # Proportion of inter-PEG bonds which are cleavable
        self.const_law = _params["phys"]["const_law"] # String representing which constitutive law we use
        self.mu_eff = np.nan # Effective chemical potential (difference between hydrogel and p-r fat)
        # Note that mu_eff is unknown and must be solved for

        # Initial conditions
        self.w_0, self.d_0, self.h_0 = tuple(_params["ics"]["dimensions"])
        self.beta_0 = _params["ics"]["beta_0"] # Initial connectivity of network
        self.zeta_0 = 0 # Initial state of degradation
        self.G_0 = _params["ics"]["G_0"] # Initial shear modulus wrt hydrated volume
        self.delta = _params["ics"]["delta"] # Initial separation of prostate and rectum (thickness of perirectal fat)
        self.phi_p0 = _params["ics"]["phi_p0"] # Initial polymer fraction.
        self.lambda_ex_0 = np.nan # Initial elastic strain of the material. This is unknown and must be solved for.

        self.soln_df = pd.DataFrame()

        # Path and saving
        self.plot_path = f"resources/{_middle_path}/plots"
        self.data_path = f"resources/{_middle_path}/data"
        self.saving = _saving

        # Plotting parameters
        self.figsize = _params["plotting"]["figsize"]
        self.nrows = _params["plotting"]["nrows"]
        self.xlabel = _params["plotting"]["xlabel"] # The latex xlabel for time
        self.outputs = _params["plotting"]["outputs"] # A list of variables to plot
        self.colours = _params["plotting"]["colours"] # A list for colours of plots
        self.ylabels = _params["plotting"]["ylabels"] # A list of latex y labels
        self.num_plots = len(self.outputs)

    def beta(self, _zeta: float) -> float:
        """Calculates the connectivity given the current degradation state, _zeta.

        :param _zeta: The current state of degradation.
        :return: The average connectivity of the network.
        """
        return self.beta_0 * (1 - self.r_deg + (1 - _zeta) * self.r_deg)

    def G(self, _zeta: float):
        """Calculates the shear modulus given the current degradation state. This
        method should be implemented by a daughter class (as the law for G depends
        on the specific hydrogel).

        :param _zeta: The current degradation state.
        :return: The current shear modulus.
        """
        raise NotImplementedError("The shear modulus method cannot be called directly "
                                  "from the Hydrogel class.")

    def dG_dzeta(self, _zeta: float):
        """Calculates the derivative of the shear modulus given the current degradation state.
        This method should be implemented by a daughter class (as the law for G depends
        on the specific hydrogel).

        :param _zeta: The current degradation state.
        :return: The derivative of the shear modulus.
        """
        raise NotImplementedError("The shear modulus derivative method cannot be called "
                                  "directly from the Hydrogel class.")

    def f(self, _zeta: float):
        """Calculates the mass loss ratio given the current degradation state. This
        method should be implemented by a daughter class (as the law for f depends
        on the specific hydrogel).

        :param _zeta: The current degradation state.
        :return: The current mass loss ratio.
        """
        raise NotImplementedError("The mass loss ratio method cannot be called directly "
                                  "from the Hydrogel class.")

    def df_dzeta(self, _zeta: float):
        """Calculates the derivative of the mass loss ratio given the current degradation state.
        This method should be implemented by a daughter class (as the law for f depends
        on the specific hydrogel).

        :param _zeta: The current degradation state.
        :return: The derivative of the mass loss ratio.
        """
        raise NotImplementedError("The mass loss ratio derivative method cannot be called "
                                  "directly from the Hydrogel class.")

    def Pi(self, _zeta: float, _lambda_ex: float, _phi_p: float):
        """Calculates the current hydrostatic pressure.

        :param _zeta: The current degradation state.
        :param _lambda_ex: The current x-component of the elastic strain.
        :param _phi_p: The current polymer fraction.
        :return: The current hydrostatic pressure.
        """
        if self.const_law == "NH":
            _Pi = self.G(_zeta) * (_phi_p / self.phi_p0) ** (1 / 3) * (1 / _lambda_ex - 1)
        else:
            raise ValueError(f"Constitutive law '{self.const_law}' not implemented.")
        return _Pi

    def omega_c(self, _zeta: float) -> float:
        """Calculates the first-order kinetic contribution to the driving force.

        :param _zeta: The current degradation state.
        :return: The first-order kinetic contribution to the driving force.
        """
        return self.k * self.h * (1 - _zeta)

    def omega_f(self, _zeta: float, _lambda_ex: float, _phi_p: float) -> float:
        """Calculates the coupled effects due to polymer mass loss to the driving
        force.

        :param _zeta: The current degradation state.
        :param _lambda_ex: The current x-component of the elastic strain.
        :param _phi_p: The current polymer fraction.
        :return: The coupled effects due to polymer mass loss to the driving force.
        """
        term1 = self.Pi(_zeta, _lambda_ex, _phi_p)
        phi_hat = _phi_p / self.phi_p0
        if self.const_law == 'NH':
            # term2 = self.G(_zeta) / (6 * _phi_p) * (_lambda_ex ** 2 + 2 / _lambda_ex - 9)
            I_1e = _lambda_ex ** 2 + 2 / _lambda_ex
            term2a = -self.G(_zeta) / 3 * phi_hat ** (1/3) * (I_1e - 3)
            term2b = self.G(_zeta) / 2 * (phi_hat ** (-2/3) * (I_1e - 3) - 3)
            term2 = term2a + term2b
        else:
            raise ValueError(f"Constitutive law {self.const_law} not implemented")
        term3a = - self.k_B * self.T / self.v * (1 - _phi_p)
        term3b = 1 - self.chi_1 * (1 - _phi_p) - 2 * self.chi_2 * _phi_p * (1 - _phi_p)
        f_prime = self.df_dzeta(_zeta)
        return self.k * (term1 + term2 + term3a * term3b) * f_prime

    def omega_g(self, _zeta: float, _lambda_ex: float, _phi_p: float) -> float:
        """Calculates the coupled effects to the driving force due to change in network
        structure, independent of mass loss.

        :param _zeta: The current degradation state.
        :param _lambda_ex: The current x-component of the elastic stretch.
        :param _phi_p: The current polymer fraction.
        :return: The coupled effects due to change in network structure to the driving force.
        """
        phi_hat = _phi_p / self.phi_p0
        if self.const_law == 'NH':
            I_1e = _lambda_ex ** 2 + 2 / _lambda_ex
            # term1 = self.G(_zeta) / 2 * I_1e * (1 - _phi_p) * self.df_dzeta(_zeta)
            term1 = (self.G(_zeta) * self.phi_p0 ** (2/3) / 2 * (I_1e - 3) *
                     (_phi_p ** (-2/3) - _phi_p ** (1/3)) * self.df_dzeta(_zeta))
            # term2 = - (1 - self.f(_zeta)) * self.dG_dzeta(_zeta) / (2 * _phi_p) * (I_1e - 3)
            term2 = - (1 - self.f(_zeta)) * self.dG_dzeta(_zeta) / 2 * (phi_hat ** (-2/3) * (I_1e - 3) - 3)
        else:
            raise ValueError(f"Constitutive law '{self.const_law}' not implemented.")
        return self.k * (term1 + term2)

    @staticmethod
    def func_lambda_phi_p(u: np.ndarray, *args):
        """The equation for the simultaneous equations needed to determine the
        stretch, lambda_ex, and the polymer fraction, phi_p, at the current
        timepoint (so func_lambda_phi_p == 0).

        :param u: A vector containing lambda_ex and phi_p.
        :param args: Other arguments needed.
        :return: An np.ndarray for the solution of the equations.
        """
        _lambda_ex, _phi_p = u[0], u[1]
        _sigma_type, _alpha = args[0], args[1]
        _G, _f, _mu_eff = args[2], args[3], args[4]
        _k_B_T, _chi_1, _chi_2 = args[5], args[6], args[7]
        _v, _w_0, _delta, _phi_p0, _lambda_ex_0 = args[8], args[9], args[10], args[11], args[12]
        if _sigma_type == "const":
            _sigma = _alpha
        elif _sigma_type == "G":
            _sigma = _alpha * _G
        elif _sigma_type == "w":
            _w = (_phi_p0 * (1 - _f) / _phi_p) ** (1/3) * _lambda_ex / _lambda_ex_0 * _w_0
            _sigma = _alpha * _w
        phi_hat = _phi_p / _phi_p0
        eqn1 = phi_hat ** (1 / 3) * (_lambda_ex ** 2 - 1 / _lambda_ex) - _sigma / _G
        if not np.isnan(_mu_eff):
            eqn2 = (_k_B_T / _v / _G * (np.log(1 - _phi_p) + _phi_p + (_chi_1 - _chi_2) * _phi_p ** 2 + 2 * _chi_2 * _phi_p ** 3)
                    + phi_hat ** (1 / 3) * (1 / _lambda_ex - 1) + _mu_eff / _v / _G)
        else:
            eqn2 = _phi_p - _phi_p0
        return [eqn1, eqn2]

    def calculate_lambda_phi_p(self, _zeta: float, _lambda_ex_guess: float,
                             _phi_p_guess: float):
        """Calculates the current values of lambda_ex and phi_p given the
        current value of zeta.

        :param _zeta: The current degradation state.
        :param _lambda_ex_guess: A guess for lambda_ex. This will normally be the
                                 value at the previous timestep.
        :param _phi_p_guess: A guess for phi_p. This will normally be the value at the
                           previous timestep.
        :return: A tuple for the current values of lambda_ex and phi_p.
        """
        _k_B_T = self.k_B * self.T
        _G = self.G(_zeta)
        _f = self.f(_zeta)
        guess = np.array([_lambda_ex_guess, _phi_p_guess])
        args_list = [self.sigma_type, self.alpha, _G, _f, self.mu_eff,
                     _k_B_T, self.chi_1, self.chi_2, self.v, self.w_0, self.delta, self.phi_p0, self.lambda_ex_0]
        soln = so.fsolve(func=Hydrogel.func_lambda_phi_p, x0=guess,
                         args=tuple(args_list))
        return float(soln[0]), float(soln[1])

    def calculate_zeta(self, _zeta_old: float, _lambda_ex_old: float, _phi_p_old: float):
        """Given the values of _zeta, _lambda_ex and _phi_p at the previous timepoint,
        calculates the value of _zeta at the current timepoint using an explicit time
        integration scheme.

        :param _zeta_old: The degradation state at the previous timepoint.
        :param _lambda_ex_old: The x-component of the elastic stretch at the previous timepoint.
        :param _phi_p_old: The polymer fraction at the previous timepoint.
        :return: The degradation state at the current timepoint.
        """
        _omega_c = self.omega_c(_zeta_old)
        _omega_f = self.omega_f(_zeta_old, _lambda_ex_old, _phi_p_old)
        _omega_g = self.omega_g(_zeta_old, _lambda_ex_old, _phi_p_old)
        _omega = _omega_c + _omega_f + _omega_g
        return _zeta_old + self.delta_t * _omega

    def solve(self, verbose=False):
        """Solves the degrading hydrogel equations for zeta, lambda_ex and phi_p.

        :return: The solution dict containing these solutions.
        """
        lambda_ex_guess, phi_p_guess = 1, 0.99
        zeta_list = [self.zeta_0]
        lambda_ex_list = []
        phi_p_list = []
        for n in range(self.N_time + 1):
            t = n * self.delta_t
            t_str = np.format_float_positional(float(t), precision=3, unique=False,
                                               fractional=False, trim='k')
            if verbose:
                print(f"Time: {t_str}")
            zeta_old = zeta_list[-1]
            # Find current lambda_ex and phi_p
            lambda_ex, phi_p = self.calculate_lambda_phi_p(zeta_old, lambda_ex_guess, phi_p_guess)
            # Update initial guesses for next time
            lambda_ex_guess, phi_p_guess = lambda_ex, phi_p
            # Find next zeta and store
            zeta = self.calculate_zeta(zeta_old, lambda_ex, phi_p)
            # If G has hit zero, we terminate the simulation as the hydrogel has lost
            # all material integrity (at some finite value of zeta)
            if self.G(zeta) < 0:
                break
            lambda_ex_list.append(lambda_ex)
            phi_p_list.append(phi_p)
            if n == 0:
                # The effective chemical potential
                dpsi_mix_dC = self.k_B * self.T * (np.log(1 - self.phi_p0) + self.phi_p0 +
                                                   (self.chi_1 - self.chi_2) * self.phi_p0 ** 2 +
                                                   2 * self.chi_2 * self.phi_p0 ** 3)
                self.mu_eff = - self.Pi(zeta_old, lambda_ex, self.phi_p0) * self.v - dpsi_mix_dC
                # The initial elastic strain
                self.lambda_ex_0 = lambda_ex
            zeta_list.append(zeta)
        N = len(lambda_ex_list)
        self.add_soln("t", np.linspace(0, (N - 1) * self.delta_t, N))
        self.add_soln("zeta", np.array(zeta_list[:-1]))
        self.add_soln("lambda_ex", np.array(lambda_ex_list))
        self.add_soln("phi_p", np.array(phi_p_list))
        self.postprocessing()
        return self.soln_df

    def add_soln(self, name: str, arr: np.ndarray):
        """Adds a solution to the solution df.

        :param name: The name of the output.
        :param arr: The solution.
        """
        self.soln_df[name] = arr

    def postprocessing(self):
        """Calculates additional outputs that can be evaluated from zeta, lambda_ex
        and phi_p.
        """
        zeta = self.soln_df["zeta"]
        lambda_ex = self.soln_df["lambda_ex"]
        phi_p = self.soln_df["phi_p"]
        # True elastic stretch
        self.add_soln("lambda_ex_hat", lambda_ex / self.lambda_ex_0)
        # Shear modulus
        self.add_soln("G", self.G(zeta))
        # Effective shear modulus
        self.add_soln("G_s", self.soln_df["G"] * (phi_p / self.phi_p0) ** (1 / 3))
        # Hydrostatic pressure
        self.add_soln("Pi", self.Pi(zeta, lambda_ex, phi_p))
        # Volume loss ratio
        self.add_soln("f_vol", self.f(zeta) * self.phi_p0)
        # Concentration of water
        self.add_soln("C", (self.phi_p0 - self.soln_df["f_vol"]) / self.v * (1 / phi_p - 1))
        # Swelling ratio
        self.add_soln("Q", 1 / phi_p)
        # Jacobian of deformation gradient tensor
        self.add_soln("J", self.phi_p0 - self.soln_df["f_vol"] + self.v * self.soln_df["C"])
        # Evolution of dimensions of cuboid
        self.add_soln("w", self.w_0 * self.soln_df["J"] ** (1 / 3) * lambda_ex / self.lambda_ex_0)
        self.add_soln("d", self.d_0 * self.soln_df["J"] ** (1 / 3) * (lambda_ex / self.lambda_ex_0) ** (- 1 / 2))
        self.add_soln("h", self.h_0 * self.soln_df["J"] ** (1 / 3) * (lambda_ex / self.lambda_ex_0) ** (- 1 / 2))
        # Evolution of stress (should return sigma_plus if sigma is constant)
        self.add_soln("sigma", self.soln_df["G"] * (phi_p / self.phi_p0) ** (1 / 3) * (lambda_ex ** 2 - 1 / lambda_ex))
        # Save data
        if not os.path.exists(self.data_path):
            os.makedirs(self.data_path)
        if self.saving:
            self.soln_df.to_csv(f"{self.data_path}/hydrogel_outputs.csv")

    def plot(self):
        """Plots all outputs referred to in the outputs list.
        """
        ncols = self.num_plots // self.nrows
        fig, axs = plt.subplots(self.nrows, ncols, figsize=self.figsize, sharex=True)
        plt.subplots_adjust(wspace=0.4 * (ncols - 1))
        axs_list = axs if ncols == 1 else [axs[i][j] for j in range(ncols) for i in range(self.nrows)]
        for k in range(self.num_plots):
            ax = axs_list[k]
            var_name = self.outputs[k]
            var_arr = self.soln_df[var_name]
            ylabel = self.ylabels[k]
            colour = self.colours[k]
            ax.plot(self.soln_df["t"], var_arr, color=colour)
            if (k + 1) % self.nrows == 0:
                ax.set_xlabel(self.xlabel)
            ax.set_ylabel(ylabel)
        if not os.path.exists(self.plot_path):
            os.makedirs(self.plot_path)
        fig.savefig(f"{self.plot_path}/hydrogel_traces.png", bbox_inches="tight")
