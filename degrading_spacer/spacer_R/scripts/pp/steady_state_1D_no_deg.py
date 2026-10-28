"""
In this file we calculate the steady state of the simulation in the case where the
gel does not degrade.
"""

import numpy as np
import scipy.optimize as so
import json

"""
Reading in our parameters
"""
parent = "phys"
trial = "initial"
sub_trial = "F_10_no_deg_mu_w_eff"
middle_path = f"{parent}/{trial}/{sub_trial}"
param_file = open(f"resources/{middle_path}/params.json")
params = json.load(param_file)


class SteadyStateR1D:

    def __init__(self, _params):
        """Initialiser method.

        :param _params: The parameters of the simulation.
        """
        self._params = _params
        k_B_T = _params["phys"]["k_B"] * _params["phys"]["T"]
        G_0 = _params["ibcs"]["G_0"]
        self.G_0_hat = G_0 * _params["phys"]["v_w"] / k_B_T
        self.alpha_hat = _params["ibcs"]["F_0"] / G_0 / (np.pi * params["phys"]["A"] ** 2)
        self.phi_n0 = _params["ibcs"]["phi_n0"]
        self.chi_0 = _params["phys"]["chi_0"]
        if params["ibcs"]["mu_w_ext"] == "ic":
            self.assign_mu_w_ext()
        else:
            self.mu_w_ext = _params["phys"]["mu_w_eff"] / k_B_T

    def assign_mu_w_ext(self):
        """If the external water chemical potential is set by the initial condition,
        we calculate it here.
        """
        p_0 = np.float_power(1 + self.alpha_hat, 1/3) - 1
        self.mu_w_ext = self.G_0_hat * p_0 + np.log(1 - self.phi_n0) + self.phi_n0 * (1 + self.chi_0 * self.phi_n0)

    @staticmethod
    def F_phi_n(phi_n, *args):
        """Function to be used to implicitly solve for the steady state polymer
        fraction. This is set by matching the chemical potential.

        :param phi_n: The variables (vector containing phi_n).
        :param args: The parameters.
        :return: The RHS of the steady state relation.
        """
        G_0_hat, alpha_hat, phi_n0, chi_0, mu_w_ext = args[0], args[1], args[2], args[3], args[4]
        term1 = G_0_hat * (np.float_power((1 + alpha_hat) * phi_n / phi_n0, 1/3) - phi_n / phi_n0)
        term2 = np.log(1 - phi_n)
        term3 = phi_n * (1 + chi_0 * phi_n)
        return 1 - (term1 + term2 + term3) / mu_w_ext

    def calculate_steady_state(self):
        """Given the input parameters, finds the spatially uniform steady state.

        :return: A dictionary containing all steady state values.
        """
        output_dict = {}
        phi_n = so.fsolve(SteadyStateR1D.F_phi_n, np.array([self.phi_n0]),
                          args=(self.G_0_hat, self.alpha_hat, self.phi_n0, self.chi_0, self.mu_w_ext))[0]
        output_dict["phi_n"] = phi_n
        output_dict["phi_w"] = self.phi_w(phi_n)
        output_dict["J"] = self.J(phi_n)
        output_dict["lambda_X"] = self.lambda_X(phi_n)
        output_dict["lambda_R"] = self.lambda_R(phi_n, output_dict["lambda_X"])
        output_dict["p"] = self.p(phi_n, output_dict["lambda_X"])
        return output_dict

    def phi_w(self, phi_n):
        """Computes the steady state water volume fraction.
        """
        return 1 - phi_n

    def J(self, phi_n):
        """Computes the steady state Jacobian.
        """
        return self.phi_n0 / phi_n

    def lambda_X(self, phi_n):
        """Computes the steady state axial stretch.
        """
        return np.float_power(self.phi_n0 / ((1 + self.alpha_hat) * phi_n), 1/3)

    def lambda_R(self, phi_n, lambda_X):
        """Computes the steady state radial stretch.
        """
        return np.sqrt(self.phi_n0 / lambda_X / phi_n)

    def p(self, phi_n, lambda_X):
        """Computes the steady state pressure.
        """
        return 1 / lambda_X - phi_n / self.phi_n0


steady_state = SteadyStateR1D(params)
print(steady_state.calculate_steady_state())
