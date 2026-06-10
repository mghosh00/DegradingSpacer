"""
This Python code solves the following nonlinear, nondimensional general system for a
degrading hydrogel cylinder being compressed axially and expanding radially. This model
assumes no X-dependence in the solution due to no-flux conditions on the circular faces.

        \\diffp{}{t}(J\\phi_w)=\\frac{\\lamdba_{X}^{2}\\mathrm{Da}_w^{-1}}{R}\\diffp{}{R}\\left(\\frac{R\\lambda_{\\Theta}^{2}\\phi_w}{J}\\diffp{\\mu_w}{R}\\right),
        \\diffp{}{t}(J\\phi_m)=\\frac{\\lambda_{X}^{2}\\mathrm{Da}_m^{-1}}{R}\\diffp{}{R}\\left(\\frac{R\\lamdba_{\\Theta}^{2}\\phi_m}{J}\\diffp{\\mu_m}{R}\\right) +
        \\diffp{f_{\\mathrm{vol}}}{t},
        \\diffp{\\zeta}{t}=1-\\zeta-\\gamma\\left(\\hat{\\mu}_{m,0}+\\log\\phi_m+1\\right)f_{\\mathrm{vol}}'(\\zeta)-
        \\frac{\\gamma}{\\v_hat}\\frac{G'(\\zeta)}{2}(\\lambda_{X}^{2}+\\lambda_{R}^{2}+\\lambda_{\\Theta}^{2}-3-2\\log J),

where J measures local volume changes, \\phi_w and \\phi_m are the volume fractions of water
and degraded polymer, respectively, \\zeta is the degradation state and G(\\zeta), f_{\\mathrm{vol}}(\\zeta)
are the shear modulus and volume loss fraction, respectively. The three principal stretches are \\lambda_{X} (which
is spatially homogeneous), \\lambda_{R} and \\lambda_{\\Theta}. The chemical potentials for water
and degraded polymer (\\mu_w and \\mu_m, respectively), are given by

        \\mu_w = \\hat{\\mu}_{w,0}+\\frac{P}{J}+\\log\\phi_w+(1-\\phi_w)(1+\\chi_0(1-\\phi_w))-\\v_hat\\phi_m,
        \\mu_m = \\hat{\\mu}_{m,0}+\\frac{P}{J\\v_hat}+\\log\\phi_m+(1-\\phi_m)-\\frac{\\phi_w}{\\v_hat}(1+\\chi_0(1-\\phi_w)),

where the pressure, p, is given by

        p = \\frac{G}{J}(\\lambda_{X}^{2}-1) - \\hat{\\alpha}\\lambda_{X}.

The second term in this equation represents the applied compressive stress on the circular
faces of the cylinder. This stress is proportional to the axial extent of the cylinder at
any given time. The Jacobian, J, can be written as

        J = \\frac{\\phi_{n,0}-f_{\\mathrm{vol}}}{1-\\phi_w-\\phi_m}.

The initial conditions are at t = 0:

        \\zeta=0, \\phi_w=1-\\phi_{n,0}, \\phi_m=0,

with boundary conditions (on a nondimensional domain [0, 1]):

        \\phi_m = 0, \\phi_w = \\phi_w^{*}(t) on R = 1,
        \\lambda_{\\Theta} = 1 on R = 0 (consistency),
        p = \\frac{G}{J}(\\lambda_{R}^{2}-1) on R = 1 (no normal stress on R = 1)

where \\phi_w^{*}(t) is determined by setting \\mu_w = \\mu_w^{p.f.} and also using
that \\phi_m = 0 on the left.

The nondimensional parameters \\mathrm{Da}_{w} and \\mathrm{Da}_{m} are Damkohler numbers for
water and degraded polymer, and they measure the ratio of diffusion to degradation timescales
for both species (in R-direction). \\gamma determines the effect the coupled terms have on the state of degradation
(other than the first-order reaction rate) and \\v_hat is the ratio of the volume of a water
molecule to the volume of a reference monomer. \\mu_{w,0} and \\mu_{m,0} are chemical potentials
of the pure species and \\chi is the water-polymer interaction parameter. Finally, \\phi_{n,0} is the
initial polymer fraction.

If we wish to have a nonlinear timestep, we will set our real time t = t(\\tau), where
the function t(\\tau) depends on some parameter \\tau and is defined within the .json
parameter files. The array of \\tau values will be defined on an array of length
N_time with constant spacing delta_tau.
"""

import os
import sys

import scipy.linalg
from fenics import *
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
np.set_printoptions(threshold=sys.maxsize)

from degrading_spacer.spacer_R.scripts import Quantity
mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams.update({'font.size': 18})
plt.rcParams['text.usetex'] = True

# Define a class for the centre line and outer boundary; these functions
# just needs to return the value true when X is close to
# the boundary 0 or 1
class Centre(SubDomain):
    def inside(self, R, on_boundary):
        return near(R[0], 0) and on_boundary


class Outer(SubDomain):
    def inside(self, R, on_boundary):
        return near(R[0], 1) and on_boundary


class Simulation:
    """A class to run the finite-element method simulation given a list of input parameters.
    """

    def __init__(self, _params: dict, _middle_path: str, _plot_coord: str,
                 _num_quants: int, _saving: list[bool], _num_lines: int,
                 _log_t: bool = False):
        """Initialiser method

        :param _params: Dictionary of all simulation parameters.
        :param _middle_path: Location of plots and data.
        :param _plot_coord: The spatial coordinate we plot against (X or x).
        :param _num_quants: The number of output quantities.
        :param _saving: Whether we save data or not.
        :param _num_lines: The number of lines to plot.
        """

        """
        Computational parameters
        """
        self.params = _params

        # Simulation number (if it exists)
        self.sim_id = 0 if not "sim_id" in self.params else self.params["sim_id"]

        # Size of time step (if the time array has a linear spacing)
        self.delta_tau = self.params["comp"]["delta_tau"]

        # Number of time steps
        self.N_time = self.params["comp"]["N_time"]

        # Number of mesh points
        self.N_R = self.params["comp"]["N_R"]

        # Tolerance for logarithmic terms in the weak form
        self.log_tol = self.params["comp"]["log_tol"]

        # Number of quantities in the solver
        self.num_quants = _num_quants

        # Whether we plot log time or linear time (boolean)
        self.log_time = True if self.params["comp"]["log_time"] == "True" else False
        self.plot_coord = _plot_coord
        self.plot_coord_tex = f"${_plot_coord}$"

        self.plotting_freq = int(self.N_time / _num_lines)
        self.saving = _saving

        """
        Define model parameters
        """

        # Initial axial length, L
        L = self.params["phys"]["L"]

        # Initial radius, A
        A = self.params["phys"]["A"]

        # Initial polymer fraction, \\phi_{n,0}
        self.phi_n0 = Constant(self.params["ibcs"]["phi_n0"])
        self.phi_n0_num = self.nums(self.phi_n0)[0]
        # Initial concentration of unreacted polymer (small but may be non-zero)
        self.phi_m0_num = self.params["ibcs"]["phi_m0"] if "phi_m0" in self.params["ibcs"] else 0.0
        self.phi_m0 = (Constant(self.phi_m0_num))

        # Volumes of water molecule and reference monomer
        v_w = Constant(self.params["phys"]["v_w"])
        v_m = Constant(self.params["phys"]["v_m"])
        self.v_hat = v_w / v_m
        # Average network polymer size
        self.N = Constant(self.params["phys"]["N"]) if "N" in self.params["phys"] else 1 / self.v_hat

        # First-order reaction rate
        k = Constant(self.params["phys"]["k"])
        h = Constant(self.params["phys"]["h"])
        t_deg = 86400 / (k * h) # k and h lead to a timescale in days, we wish to scale to seconds

        # Diffusive coefficients for water and degraded monomer
        D_w = Constant(self.params["phys"]["D_w"])
        D_m = Constant(self.params["phys"]["D_m"])

        # Damkohler numbers in radial direction
        self.Da_w = A ** 2 / (t_deg * D_w)
        self.Da_m = A ** 2 / (t_deg * D_m)

        k_B_T = Constant(self.params["phys"]["k_B"] * self.params["phys"]["T"])
        self.gamma = k_B_T / (h * v_w)
        # Difference between external water chemical potential and pure water chemical
        # potential (constant)
        self.mu_w_eff = Constant(self.params["phys"]["mu_w_eff"] / k_B_T)

        # Interaction parameter
        self.chi_0 = Constant(self.params["phys"]["chi_0"])

        # Densities of phases
        self.rho_w = 1000 # density of water does not change
        self.rho_p = self.params["phys"]["rho_p"]
        self.rho_0 = self.rho_w * (1 - self.phi_n0_num - self.phi_m0_num) + self.rho_p * (self.phi_n0_num + self.phi_m0_num)

        # Initial shear modulus
        G_0 = Constant(self.params["ibcs"]["G_0"])
        self.G_0_hat = G_0 * v_w / k_B_T

        # Size of compressive stress on gel
        alpha = self.params["ibcs"]["alpha"]
        alpha = alpha * np.pi * A ** 2
        alpha_hat = alpha * L / self.params["ibcs"]["G_0"] / (np.pi * A ** 2)
        self.alpha_hat = Constant(alpha_hat)

        # Initial axial stretch (can be worked out from boundary and initial conditions)
        lambda_X0 = (alpha_hat + 1) ** (-1/3)
        self.lambda_X0 = Constant(float(lambda_X0))

        # Degradation of network parameters
        self.r_deg = Constant(self.params["phys"]["r_deg"])
        self.beta_0 = Constant(self.params["ibcs"]["beta_0"])
        self.xi_0 = (1/2 + (1/self.beta_0 - 3/4) ** (1/2)) * (3/2 - (1/self.beta_0 - 3/4) ** (1/2)) ** 3
        self.P_infinity_0 = - 1/2 + (1/self.beta_0 - 3/4) ** (1/2)

        # Turning off degradation
        if "deg" in self.params["phys"]:
            self.deg = self.params["phys"]["deg"]
        else:
            self.deg = 1

        self.R = Expression('x[0]', degree=1)

        self.phi_n0_num, self.phi_m0_num, self.v_hat_num = self.nums(self.phi_n0, self.phi_m0, self.v_hat)
        self.Da_w_num, self.Da_m_num, self.G_0_hat_num = self.nums(self.Da_w, self.Da_m, self.G_0_hat)
        self.gamma_num, self.chi_0_num = self.nums(self.gamma, self.chi_0)
        self.alpha_hat_num, self.lambda_X0_num = self.nums(self.alpha_hat, self.lambda_X0)
        self.r_deg_num, self.beta_0_num, self.N_num =  self.nums(self.r_deg, self.beta_0, self.N)
        self.xi_0_num, self.P_infinity_0_num = self.nums(self.xi_0, self.P_infinity_0)

        # Extra terms (booleans)
        if "extra_terms" in _params:
            # Whether we include the concentration of water in the degradation free energy
            self.C_w_deg = _params["extra_terms"]["C_w_deg"]
            # Whether we include mixing of network polymer in the mixing free energy
            self.network_mixing = _params["extra_terms"]["network_mixing"]
        else:
            self.C_w_deg, self.network_mixing = 0, 0

        # Nondimensional water chemical potential on left. This is e.g. mu_w_eff to simulate external
        # environment or "ic" to match the phi_w initial condition
        if self.params["ibcs"]["mu_w_ext"] == "ic":
            self.assign_mu_w_ext()
        else:
            self.mu_w_ext = self.mu_w_eff
            self.mu_w_ext_num = self.nums(self.mu_w_ext)[0]

        # Creating file paths
        self.data_path = f"resources/{_middle_path}/data"
        self.plot_path = f"resources/{_middle_path}/plots"

        # Run the initial methods
        self.create_mesh()
        self.initialise_timesteps()
        self.initialise_quantities()
        self.assign_boundary_conditions()

    def assign_mu_w_ext(self):
        """If we wish the external chemical potential to match the initial chemical potential
        in the gel, then we use this method to calculate this potential and assign it.
        """
        phi_w0 = 1 - self.phi_n0_num - self.phi_m0_num
        self.mu_w_ext_num = ((1 / self.lambda_X0_num - 1) * self.G_0_hat_num + np.log(phi_w0)
                             + (1 - phi_w0) * (1 + self.chi_0_num * (1 - phi_w0)) - self.v_hat_num * self.phi_m0_num)
        if self.C_w_deg:
            self.mu_w_ext_num += self.v_hat_num / (2 * self.gamma_num)
        if self.network_mixing:
            self.mu_w_ext_num -= self.phi_n0_num / self.N_num
        self.mu_w_ext = Constant(self.mu_w_ext_num)

    @staticmethod
    def nums(*constants: Constant):
        return tuple([float(constant(0.0)) for constant in constants])

    def create_mesh(self):
        """
        Create the mesh and function space.
        """

        self.mesh = IntervalMesh(self.N_R, 0, 1)

        # get the R coodinates
        self.R = SpatialCoordinate(self.mesh)[0]
        self.R_arr = np.linspace(0, 1, self.N_R + 1)

        # Set up function space
        P1 = FiniteElement("CG", self.mesh.ufl_cell(), 1)
        P0 = FiniteElement("R", self.mesh.ufl_cell(), 0)

        # For vars eta_w, phi_m, zeta, u_r, p, mu_w, lambda_X
        element = MixedElement([P1, P1, P1, P1, P1, P1, P0])
        self.V = FunctionSpace(self.mesh, element)

    def initialise_timesteps(self):
        """Create various quantities representing the time-dependent arrays.
        """
        t_tau = self.params["comp"]["t(tau)"] if "t(tau)" in self.params["comp"] else "tau"
        self.t = Expression(t_tau, degree=1, tau=0.0,
                            delta_tau=self.delta_tau, N_time=self.N_time, domain=self.mesh)
        self.t_next = Expression(t_tau, degree=1, tau=self.delta_tau,
                                 delta_tau=self.delta_tau, N_time=self.N_time, domain=self.mesh)
        self.delta_t = self.t_next - self.t
        self.t_final = float(Expression(t_tau, degree=1, tau=self.N_time * self.delta_tau,
                                        delta_tau=self.delta_tau, N_time=self.N_time, domain=self.mesh)(0.0))

    def fenics_to_numpy(self, *fns: Function):
        """Converts a FEniCS function to numpy

        :param fns: The functions
        :return: The numpy arrays for the coordinates and function
        """
        # If numpy arrays are passed, just return them back
        mesh_array = (self.mesh if isinstance(self.mesh, np.ndarray)
                      else np.array(self.mesh.coordinates()))
        f_arrays = [(f if isinstance(f, np.ndarray)
                    else f.compute_vertex_values(self.mesh))
                    for f in fns]
        return tuple([mesh_array] + f_arrays)

    def R_t_to_r_t(self, _eta_Theta: np.array, *_quantities: Quantity):
        """Change the quantity from (R, t) coordinates to (r, t) where
        r = lambda_Theta * R. We also fit onto the new mesh, which
        will involve some interpolation.

        :param _eta_Theta: The log-azimuthal stretch.
        :param _quantities: A tuple of quantities in (R, t) coordinates (np array).
        :return: The new tuple of arrays in (r, t) coordinates.
        """
        _lambda_Theta = np.exp(_eta_Theta)
        _r = _lambda_Theta * self.R_arr
        f_part_list = []
        for quantity in _quantities:
            _, _f = self.fenics_to_numpy(quantity.f)
            # How many points there are in the (r, t) domain
            N_part = int(self.N_R * _lambda_Theta[-1])
            # Shrink region to [0, 1] (using transformation) and interpolate onto
            # only the left part of the grid
            f_part = np.interp(np.linspace(0, 1, N_part + 1),
                               np.linspace(0, 1, self.N_R + 1),
                               _f)
            # Fill the right of array with NaNs if domain has been compressed
            if self.N_R - N_part >= 0:
                f_part = np.concatenate([f_part, np.full(self.N_R - N_part, np.nan)])
                quantity.plotting_mesh = np.linspace(0, 1, self.N_R + 1)
            # Else, if domain has expanded, we must change the mesh
            else:
                dr = 1 / self.N_R
                N_swell = N_part - self.N_R
                plotting_mesh = np.linspace(0, 1 + N_swell * dr, self.N_R + N_swell + 1)
                # Update the fixed mesh of the quantity
                quantity.plotting_mesh = plotting_mesh

            f_part_list.append(f_part)

        return tuple(f_part_list)

    def initialise_quantities(self):
        """
        Define the solutions of the problem as quantities and set up the initial conditions.
        """

        eta_w = Quantity("$\\phi_{w}$", "Blues", 0, self.mesh, log=True)
        phi_m = Quantity("$\\phi_{m}$", "Reds", 1, self.mesh)
        zeta = Quantity("$\\zeta$", "BuPu", 2, self.mesh)
        u_r = Quantity("$u_r$", "inferno", 3, self.mesh)
        p = Quantity("$p$", "Oranges", 4, self.mesh)
        mu_w = Quantity("$\\mu_w$", "YlOrBr", 5, self.mesh)
        # These quantities are just for plotting purposes
        eta_J = Quantity("$J$", "Greens", 6, self.mesh, log=True)
        eta_R = Quantity("$\\lambda_{R}$", "viridis", 7, self.mesh, log=True)
        eta_Theta = Quantity("$\\lambda_{\\Theta}$", "cividis", 8, self.mesh, log=True)
        sigma_RR = Quantity("$\\sigma_{RR}$", "plasma", 9, self.mesh)
        sigma_TT = Quantity("$\\sigma_{\\Theta\\Theta}$", "plasma_r", 10, self.mesh)
        phi_n = Quantity("$\\phi_{n}$", "RdPu", 11, self.mesh)
        G = Quantity("$G(\\zeta)$", "Purples", 12, self.mesh)
        mu_m = Quantity("$\\mu_m$", "Greys", 13, self.mesh)
        self.quantities = {"eta_w": eta_w, "phi_m": phi_m, "zeta": zeta, "u_r": u_r, "p": p, "mu_w": mu_w,
                           "eta_R": eta_R, "eta_Theta": eta_Theta, "sigma_RR": sigma_RR, "sigma_TT": sigma_TT,
                           "eta_J": eta_J, "phi_n": phi_n, "G": G, "mu_m": mu_m}
        q_names_plotting = list(self.quantities.keys())
        q_names_solving = q_names_plotting[:6] + ["eta_X"]
        # Set up the functions from the joint space
        test_functions = TestFunctions(self.V)
        self.test_fn_dict = {q_names_solving[i]: test_functions[i] for i in range(self.num_quants)}

        w_0 = self.create_initial_conditions()
        self.w_old = project(w_0, self.V)

        self.w = Function(self.V)
        functions = split(self.w)
        old_functions = split(self.w_old)
        self.fn_dict = {q_names_solving[i]: functions[i] for i in range(self.num_quants)}
        self.old_fn_dict = {q_names_solving[i]: old_functions[i] for i in range(self.num_quants)}
        f_tuple = self.w_old.split(deepcopy=True)
        self.eta_X_f = f_tuple[-1]

        for i in range(len(q_names_solving) - 1):
            q_name = q_names_solving[i]
            self.quantities[q_name].set_sym_functions(self.fn_dict[q_name], self.test_fn_dict[q_name],
                                                      self.old_fn_dict[q_name])

            # Associate functions with "f" values (used in plotting/recording)
            self.quantities[q_name].f = f_tuple[i]
        eta_J.f = np.full(self.N_R + 1, 0)
        eta_R.f = np.full(self.N_R + 1, -1/2 * np.log(self.lambda_X0_num))
        eta_Theta.f = np.full(self.N_R + 1, -1/2 * np.log(self.lambda_X0_num))
        sigma_RR.f = np.full(self.N_R + 1, 0)
        sigma_TT.f = np.full(self.N_R + 1, 0)
        phi_n.f = np.full(self.N_R + 1, self.phi_n0_num)
        # G is initially spatially uniform
        G.f = np.full(self.N_R + 1, 1)
        mu_m.f = np.full(self.N_R + 1, np.nan)

    def create_initial_conditions(self):
        """Sets up the initial conditions of the simulation.

        :return: A FEniCS function containing the initial conditions.
        """
        eta_w0 = np.log(1 - self.phi_n0_num - self.phi_m0_num)
        p_0 = (self.alpha_hat_num + 1) ** (1/3) - 1
        lambda_T0 = (self.alpha_hat_num + 1) ** (1/6)
        # ICs for eta_w, phi_m, zeta, u_r, p, mu_w, eta_X
        ics = ("eta_w0", "phi_m0", "0.0", "x[0] * (lambda_T0 - 1)", "p_0", "mu_w0", "eta_X0")
        return Expression(ics, degree=1, eta_w0=eta_w0, phi_m0=self.phi_m0, lambda_T0=lambda_T0,
                          p_0=Constant(p_0), mu_w0=self.mu_w_ext, eta_X0=Constant(np.log(self.lambda_X0_num)))

    def compute_G(self, _zeta):
        """Computes G as a function of the degradation state.

        :param _zeta: The degradation state.
        :return: The shear modulus.
        """
        beta = self.beta_0_num * (1 - self.r_deg_num + (1 - _zeta) * self.r_deg_num)
        xi = (1/2 + pow(1/beta - 3/4, 1/2)) * pow(3/2 - pow(1/beta - 3/4, 1/2), 3)
        if isinstance(_zeta, np.ndarray):
            _G = xi / self.xi_0_num
        else:
            _G = conditional(gt(xi / self.xi_0_num, 0), xi / self.xi_0_num, 0)
        return _G

    def compute_dG_dzeta(self, _zeta):
        """Computes the derivative G as a function of the degradation state.

        :param _zeta: The degradation state.
        :return: The derivative of the shear modulus.
        """
        beta = self.beta_0_num * (1 - self.r_deg_num + (1 - _zeta) * self.r_deg_num)
        factor1 = - 2 * self.beta_0_num * self.r_deg_num / self.xi_0_num / beta ** 2
        factor2 = pow((3/2 - pow(1/beta - 3/4, 1/2)), 2)
        return factor1 * factor2

    def compute_f_vol(self, _zeta):
        """Computes f_vol as a function of the degradation state.

        :param _zeta: The degradation state.
        :return: The volume loss fraction.
        """
        beta = self.beta_0_num * (1 - self.r_deg_num + (1 - _zeta) * self.r_deg_num)
        P_infinity = - 1/2 + pow(1/beta - 3/4, 1/2)
        return (pow(P_infinity, 4) - pow(self.P_infinity_0_num, 4)) / (1 - pow(self.P_infinity_0_num, 4)) * self.phi_n0_num

    def compute_df_vol_dzeta(self, _zeta):
        """Computes the derivative of f_vol as a function of the degradation state.

        :param _zeta: The degradation state.
        :return: The derivative of the volume loss fraction.
        """
        beta = self.beta_0_num * (1 - self.r_deg_num + (1 - _zeta) * self.r_deg_num)
        P_infinity = - 1/2 + pow(1/beta - 3/4, 1/2)
        factor1 = 2 * self.beta_0_num * self.r_deg_num * pow(P_infinity, 3) * self.phi_n0_num
        factor2 = pow(1/beta - 3/4, -1/2)
        denominator = pow(beta, 2) * (1 - pow(self.P_infinity_0_num, 4))
        return factor1 * factor2 / denominator

    def assign_boundary_conditions(self):
        """Assign the boundary conditions of the simulation to each function.
        """
        self.markers = MeshFunction("size_t", self.mesh, self.mesh.topology().dim() - 1)
        self.markers.set_all(0)

        # Define the boundary conditions at the centre line and outer boundary
        centre = Centre()
        centre.mark(self.markers, 1)
        outer = Outer()
        outer.mark(self.markers, 2)
        self.ds = Measure('ds', domain=self.mesh, subdomain_data=self.markers)
        bcs = []

        # No monomer outside domain
        bc_outer_phi_m = DirichletBC(self.V.sub(1), 0.0, self.markers, 2)
        bcs.append(bc_outer_phi_m)

        # Fixed centre line condition on u_r
        bc_centre_u_r = DirichletBC(self.V.sub(3), 0.0, self.markers, 1)
        bcs.append(bc_centre_u_r)

        # Water matching external chemical potential
        bc_outer_mu_w = DirichletBC(self.V.sub(5), self.mu_w_ext_num, self.markers, 2)
        bcs.append(bc_outer_mu_w)

        self.bcs = bcs

    def calculate_mus(self, _phi_w, _phi_m, _p, _zeta):
        """Computes the chemical potentials for water and degraded monomer.

        :param _phi_w: The water volume fraction.
        :param _phi_m: The degraded monomer volume fraction.
        :param _p: The pressure.
        :return: A tuple containing the water and degraded monomer chemical potentials.
        """
        _, _phi_w_arr, _phi_m_arr, _p_arr, _zeta_arr = self.fenics_to_numpy(_phi_w, _phi_m, _p, _zeta)
        _mu_w_arr = (self.G_0_hat_num * _p_arr + np.log(_phi_w_arr) +
                     (1 - _phi_w_arr) * (1 + self.chi_0_num * (1 - _phi_w_arr)) - self.v_hat_num * _phi_m_arr)
        if self.C_w_deg:
            _mu_w_arr += self.v_hat_num / (2 * self.gamma_num) * (1 - _zeta_arr) ** 2
        if self.network_mixing:
            _mu_w_arr -= (1 - _phi_w_arr - _phi_m_arr) / self.N_num
        _mu_m_arr = (self.G_0_hat_num * _p_arr / self.v_hat_num + np.log(_phi_m_arr) + 1 - _phi_m_arr -
                     _phi_w_arr / self.v_hat_num * (1 + self.chi_0_num * (1 - _phi_w_arr)))
        if self.network_mixing:
            _mu_m_arr -= (1 - _phi_w_arr - _phi_m_arr) / (self.N_num * self.v_hat_num)
        return _mu_w_arr, _mu_m_arr

    @staticmethod
    def calculate_a(_eta_Theta_arr):
        """Calculate a, the current radius at the outer boundary.

        :param _eta_Theta_arr: The current log-stretch eta_Theta.
        :return: The radius of the cylinder.
        """
        return np.exp(_eta_Theta_arr[-1])

    def calculate_m(self, _eta_w, _phi_m, _zeta):
        """Calculates the (dimensionless) mass of the hydrogel at a specific timepoint.

        :param _eta_w: The log-water volume fraction.
        :param _phi_m: The monomer volume fraction.
        :param _zeta: The degradation state.
        :return: The mass of the gel.
        """
        J = (self.phi_n0 - self.compute_f_vol(_zeta)) / (1 - exp(_eta_w) - _phi_m)
        m = 2 / self.rho_0 * assemble(self.R * (exp(_eta_w) * self.rho_w + (1 - exp(_eta_w)) * self.rho_p) * J * dx)
        return float(m)

    def prepare_figure(self, short_quants, nrows, ncols):
        """Set up figure for the overall plot
        """
        self.short_quants = short_quants
        self.plotting_quants = [self.quantities[short_quants[i]] for i in range(len(short_quants))]
        self.fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(8 * ncols, (10 * nrows)/3), sharex=True)
        plt.subplots_adjust(wspace=0.1 * (ncols - 1))
        if ncols != 1:
            axs_list = [axs[i][j] for j in range(ncols) for i in range(nrows)]
        else:
            axs_list = [axs[i] for i in range(nrows)]
        Quantity.set_axs(self.plotting_quants, axs_list[:])
        t_colorbar_init = 1e-3 if self.log_time else 0.0
        if self.log_time:
            self.norm = mpl.colors.LogNorm(vmin=t_colorbar_init, vmax=self.t_final)
        else:
            self.norm = mpl.colors.Normalize(vmin=0.0, vmax=self.t_final)

        for quantity in self.plotting_quants:
            quantity.initialise_dataframe(self.R_arr)

        Quantity.plot_quantities(self.plotting_quants, self.norm, t_colorbar_init, self.saving)

    def create_weak_form(self, p_and_b: bool):
        """Creates the weak form for the simulation. To be overridden by a user.

        :return: The weak form object.
        """
        qs = self.quantities
        eta_w, phi_m, zeta, u_r, p, mu_w = qs["eta_w"], qs["phi_m"], qs["zeta"], qs["u_r"], qs["p"], qs["mu_w"]

        # Retrieve eta_X
        eta_X, eta_X_v, eta_X_old = self.fn_dict["eta_X"], self.test_fn_dict["eta_X"], self.old_fn_dict["eta_X"]

        # Network volume fraction
        phi_n = 1 - exp(eta_w.u) - phi_m.u
        phi_n_old = 1 - exp(eta_w.u_old) - phi_m.u_old

        # Shear modulus and volume loss fraction
        G = self.compute_G(zeta.u)
        dG_dzeta = self.compute_dG_dzeta(zeta.u)
        f_vol = self.compute_f_vol(zeta.u)
        df_vol_dzeta = self.compute_df_vol_dzeta(zeta.u)

        # Stretches and Jacobian
        lambda_R = u_r.u.dx(0) + 1
        lambda_R_old = u_r.u_old.dx(0) + 1
        lambda_Theta = u_r.u / self.R + 1
        lambda_Theta_old = u_r.u_old / self.R + 1
        J = exp(eta_X) * lambda_R * lambda_Theta
        _J = (self.phi_n0 - f_vol) / phi_n

        # Define the time derivatives
        deta_w_dt = (eta_w.u - eta_w.u_old) / self.delta_t
        dphi_m_dt = (phi_m.u - phi_m.u_old) / self.delta_t
        dzeta_dt = (zeta.u - zeta.u_old) / self.delta_t
        dJ_dt = (exp(eta_X) * lambda_R * lambda_Theta - exp(eta_X_old) * lambda_R_old * lambda_Theta_old) / self.delta_t

        # Find intermediate expressions for the derivatives of chemical potentials
        phi_w_dmu_w_dR = (exp(eta_w.u) * self.G_0_hat * p.u.dx(0) + (1 - exp(eta_w.u)) * exp(eta_w.u).dx(0)
                          - 2 * self.chi_0 * exp(eta_w.u) * (1 - exp(eta_w.u)) * exp(eta_w.u).dx(0)
                          - self.v_hat * exp(eta_w.u) * phi_m.u.dx(0))
        phi_w_dmu_w_dR = exp(eta_w.u) * mu_w.u.dx(0)

        phi_m_dmu_m_dR = (phi_m.u * self.G_0_hat * p.u.dx(0) / self.v_hat + (1 - phi_m.u) * phi_m.u.dx(0)
                          - self.chi_0 / self.v_hat * phi_m.u * (1 - 2 * exp(eta_w.u)) * exp(eta_w.u).dx(0)
                          - phi_m.u * exp(eta_w.u).dx(0) / self.v_hat)

        """
        Define the weak form
        """

        # Weak form for the phi_w equation
        # Fun_phi_w = (self.R * (self.phi_n0 - f_vol) *
        #              ((self.phi_n0 - f_vol) * (phi_w.u * dphi_m_dt + (1 - phi_m.u) * dphi_w_dt) -
        #               phi_n * df_vol_dzeta * dzeta_dt * phi_w.u) * phi_w.v +
        #              (self.R * exp(2 * (self.eta_X_const + eta_Theta.u)) * pow(phi_n, 3) *
        #               phi_w_dmu_w_dR / self.Da_w * phi_w.v.dx(0))) * dx
        Fun_mu_w = (self.R * (deta_w_dt * exp(eta_w.u) * J + dJ_dt * exp(eta_w.u)) * mu_w.v +
                    self.R * exp(eta_X) * lambda_Theta / lambda_R * phi_w_dmu_w_dR / self.Da_w * mu_w.v.dx(0)) * dx
        # Fun_mu_w = self.R * (deta_w_dt * exp(eta_w.u) * eta_w.v + eta_w.u.dx(0) * exp(eta_w.u) * eta_w.v.dx(0) / self.Da_w) * dx

        # Weak form for the phi_m equation
        if p_and_b:
            Fun_phi_m = phi_m.u * phi_m.v * dx
        else:
            Fun_phi_m = (self.R * (dphi_m_dt * J + dJ_dt * phi_m.u - df_vol_dzeta * dzeta_dt) * phi_m.v +
                         self.R * exp(eta_X) * lambda_Theta / lambda_R * phi_m_dmu_m_dR / self.Da_m * phi_m.v.dx(0)) * dx
            # Fun_phi_m = self.R * (dphi_m_dt * phi_m.v + phi_m.u.dx(0) * phi_m.v.dx(0) / self.Da_m) * dx

        # Weak form for the zeta equation
        if self.deg:
            # Fun_zeta = self.R * (dzeta_dt - 1 + zeta.u +
            #                      self.gamma * self.v_hat * (ln(phi_m.u + self.log_tol) + 1) * df_vol_dzeta +
            #                      self.gamma * self.G_0_hat * dG_dzeta / 2 * (exp(2 * eta_X) + pow(lambda_R, 2) +
            #                                                                  pow(lambda_Theta, 2) - 3 - 2 * ln(J + self.log_tol))) * zeta.v * dx
            Fun_zeta = self.R * (dzeta_dt - 1 + zeta.u) * zeta.v * dx
        else:
            Fun_zeta = dzeta_dt * zeta.v * dx

        # Weak form for the radial coordinate
        Fun_u_r = ((G * (lambda_Theta - 1 / lambda_Theta) - exp(eta_X) * p.u * lambda_R) * u_r.v +
                   self.R * (G * (lambda_R - 1 / lambda_R) - exp(eta_X) * p.u * lambda_Theta) * u_r.v.dx(0)) * dx
        # Fun_r = (self.R - r.u) * r.v * dx

        # Weak form for the pressure (Lagrange multiplier)
        Fun_p = self.R * (J * phi_n - self.phi_n0 + f_vol) * p.v * dx
        # Fun_eta_J = (eta_J.u - 1) * eta_J.v * dx
        # Fun_p = self.R * (p.u + 1 - 1 / self.lambda_X0) * p.v * dx

        # Weak form for the water chemical potential (algebraic constraint)
        Fun_eta_w = self.R * (mu_w.u - self.G_0_hat * p.u - eta_w.u -
                              (1 - exp(eta_w.u)) * (1 + self.chi_0 * (1 - exp(eta_w.u))) + self.v_hat * phi_m.u) * eta_w.v * dx
        # Fun_eta_w = self.R * (mu_w.u - self.mu_w_ext) * mu_w.v * dx

        # Weak form for the axial stretch (integral constraint)
        Fun_eta_X = self.R * (G - (self.alpha_hat + G) * exp(2 * eta_X)
                              + p.u * J) * eta_X_v * dx
        # Fun_eta_X = self.R * (exp(eta_X) - 1.0) * eta_X_v * dx

        # Combining the weak forms
        Fun = Fun_mu_w + Fun_phi_m + Fun_zeta + Fun_u_r + Fun_p + Fun_eta_w + Fun_eta_X
        return Fun

    def solve(self, t1_solns: dict = None, p_and_b: bool = False):
        """Solves the problem using the finite element method.
        """

        # Get quantities and set up some lists
        qs = self.quantities
        eta_w, phi_m, zeta, u_r, p, mu_w, eta_J, eta_R, eta_Theta, sigma_RR, sigma_TT, phi_n, G, mu_m = (qs["eta_w"], qs["phi_m"],
                                                                                                         qs["zeta"], qs["u_r"], qs["p"],
                                                                                                         qs["mu_w"], qs["eta_J"],
                                                                                                         qs["eta_R"], qs["eta_Theta"], qs["sigma_RR"],
                                                                                                         qs["sigma_TT"], qs["phi_n"],
                                                                                                         qs["G"], qs["mu_m"])
        t_list = [float(self.t(0.0))]
        # Lists of averages to record (phi_w_avg, phi_m_avg, eta_J_avg, G_avg)
        avgs_dict = {"phi_w": [eta_w.get_average()], "phi_m": [phi_m.get_average()],
                     "J": [eta_J.get_average()], "G": [G.get_average()]}
        phi_w_ext_list = [1 - self.phi_n0_num - self.phi_m0_num]
        a_list = [1 / np.sqrt(self.lambda_X0_num)]
        lambda_X_list = [self.lambda_X0_num]
        m_list = [1.0]
        suffixes = {"_p_and_b": p_and_b}
        self.suffix = "".join([k for k in suffixes if suffixes[k]])

        Fun = self.create_weak_form(p_and_b)
        # Define the Jacobian, problem and solver
        jacobian = derivative(Fun, self.w)

        """
        Loop over time steps and solve
        """
        for n in range(self.N_time):
            self.t_fl = float(self.t_next(0.0))
            problem = NonlinearVariationalProblem(Fun, self.w, self.bcs, jacobian)
            solver = NonlinearVariationalSolver(problem)
            solver.parameters["nonlinear_solver"] = "newton"
            solver.parameters["newton_solver"]["relaxation_parameter"] = 1.0
            solver.parameters["newton_solver"]["absolute_tolerance"] = 1e-10
            solver.parameters["newton_solver"]["relative_tolerance"] = 1e-9
            print("Time:", np.round(self.t_fl, 3), "It:", n + 1)

            # Solve
            solver.solve()
            eta_w.f, phi_m.f, zeta.f, u_r.f, p.f, mu_w.f, eta_X_f = self.w.split(deepcopy=True)
            _, eta_w_arr, phi_m_arr, zeta_arr, u_r_arr, p_arr = self.fenics_to_numpy(eta_w.f, phi_m.f, zeta.f,
                                                                                     u_r.f, p.f)

            # Record all other variables
            phi_n.f = 1 - np.exp(eta_w_arr) - phi_m_arr
            eta_J.f = np.log((self.phi_n0_num - self.compute_f_vol(zeta_arr)) / phi_n.f)
            eta_R.f = np.log(np.gradient(u_r_arr, self.R_arr) + 1)
            eta_Theta.f = np.log(u_r_arr / self.R_arr + 1)
            eta_J_stretches = float(eta_X_f(0.0)) + eta_R.f + eta_Theta.f
            error_J = eta_J.f - eta_J_stretches
            print(error_J[400:410])
            G_arr = self.compute_G(zeta_arr)
            G.f = G_arr
            sigma_RR.f = G_arr * np.exp(-eta_J.f) * (np.exp(2 * eta_R.f) - 1) - p_arr
            sigma_TT.f = G_arr * np.exp(-eta_J.f) * (np.exp(2 * eta_Theta.f) - 1) - p_arr
            mu_w.f, mu_m.f = self.calculate_mus(np.exp(eta_w_arr), phi_m.f, p.f, zeta.f)

            # Update some variables
            self.t.tau += self.delta_tau
            self.t_next.tau += self.delta_tau
            t_list.append(float(self.t(0.0)))
            delta_t_fl = t_list[-1] - t_list[-2]

            # Record some response variables
            phi_w_ext_list.append(np.exp(eta_w_arr)[-1])
            a_list.append(self.calculate_a(eta_Theta.f))
            lambda_X_list.append(np.exp(float(eta_X_f(0.0))))
            m_list.append(self.calculate_m(eta_w.f, phi_m.f, zeta.f))

            # Record various averages
            avgs_dict["phi_w"].append(eta_w.get_average())
            avgs_dict["phi_m"].append(phi_m.get_average())
            avgs_dict["J"].append(eta_J.get_average())
            avgs_dict["G"].append(G.get_average())

            self.w_old.assign(self.w)

            # Change coordinates onto the fixed domain for plotting
            (eta_w.plotting_f, phi_m.plotting_f, zeta.plotting_f,
             eta_J.plotting_f, p.plotting_f, eta_R.plotting_f,
             eta_Theta.plotting_f, u_r.plotting_f, sigma_RR.plotting_f,
             sigma_TT.plotting_f, phi_n.plotting_f, G.plotting_f,
             mu_w.plotting_f, mu_m.plotting_f) = self.R_t_to_r_t(eta_Theta.f, eta_w, phi_m, zeta, eta_J, p,
                                                                 eta_R, eta_Theta, u_r, sigma_RR, sigma_TT,
                                                                 phi_n, G, mu_w, mu_m)

            # plot at the current timepoint if needed
            G_min = np.min(G_arr)

            if G_min < 0.0:
                print("Shear modulus has reached zero, exiting...")
                Quantity.plot_quantities(self.plotting_quants, self.norm, self.t_fl, self.saving,
                                         plot_coord=self.plot_coord)
                break
            if np.exp(eta_w_arr)[-1] > 1.0:
                print("Water fraction has reached 1 on the outer boundary, exiting...")
                Quantity.plot_quantities(self.plotting_quants, self.norm, self.t_fl, self.saving,
                                         plot_coord=self.plot_coord)
                break

            if (n + 1) % self.plotting_freq == 0:
                Quantity.plot_quantities(self.plotting_quants, self.norm, self.t_fl, self.saving,
                                         plot_coord=self.plot_coord)

        # Save all relevant quantities
        if any(self.saving) and not os.path.isdir(self.data_path):
            os.makedirs(self.data_path)
        file_names = [f"{self.data_path}/_{q}_{self.plot_coord}.csv" for q in self.short_quants]
        Quantity.write_to_csv(self.plotting_quants, self.saving, file_names)

        # Creating np arrays for later
        self.times = np.array(t_list)
        self.phi_w_avg_arr = np.array(avgs_dict["phi_w"])
        self.phi_m_avg_arr = np.array(avgs_dict["phi_m"])
        self.J_avg_arr = np.array(avgs_dict["J"])
        self.G_avg_arr = np.array(avgs_dict["G"])
        self.phi_w_ext_arr = np.array(phi_w_ext_list)
        self.lambda_X_arr = np.array(lambda_X_list)
        self.a_arr = np.array(a_list)
        self.m_arr = np.array(m_list)

    def assign_t1_functions(self, t1_solns: dict):
        """If we have an early-time similarity solution, we use this solution as our
        initial guess.

        :param t1_solns: A dictionary containing solutions at the first timestep.
        """
        all_names = list(self.old_fn_dict.keys())
        w_old_vector = self.w_old.sub(0).vector()
        # Awful code below as FEniCS and numpy do not have compatible indexing
        # and FEniCS does not have a workable alternative. But it works.
        phi_f_arr_rev = np.flip(t1_solns["phi_f"])
        u_s_arr_rev = np.flip(t1_solns["u_s"])
        w_old_vector[0], w_old_vector[1] = phi_f_arr_rev[0], phi_f_arr_rev[1]
        w_old_vector[5], w_old_vector[10] = u_s_arr_rev[0], u_s_arr_rev[1]
        step = len(all_names) - 2
        for i in range(2, self.N_R + 1):
            w_old_vector[step * i] = phi_f_arr_rev[i]
            w_old_vector[step * i + 4] = u_s_arr_rev[i]
        w_old_vector[6 * (self.N_R + 1)] = t1_solns["v"]
        w_old_vector[6 * (self.N_R + 1) + 1] = t1_solns["a"]
        # Move the timesteps forward
        self.t.tau += self.delta_tau
        self.t_next.tau += self.delta_tau

    def plot_traces(self):
        """Plots time traces of various quantities.
        """

        # Set up the colorbars and label the plots
        Quantity.annotate_plots(self.plotting_quants, self.fig, self.norm, self.plot_coord_tex)

        # Check plot directory exists
        if not os.path.exists(self.plot_path):
            os.makedirs(self.plot_path)
        # Save figure
        self.fig.savefig(f"{self.plot_path}/_time_traces_{self.plot_coord}{self.suffix}.png", bbox_inches="tight")

    def plot_responses(self):
        # Create figure for the water vol fraction on left, eta_X and left boundary over time
        fig_resp, axs_resp = plt.subplots(nrows=4, ncols=1, figsize=(8, 10), sharex=True)
        ax_phi_w_ext, ax_lambda_X, ax_a, ax_m = axs_resp
        ax_phi_w_ext.plot(self.times, self.phi_w_ext_arr, lw=2, color='deepskyblue')
        ax_phi_w_ext.set_ylabel("$\\phi_{w}^{\\mathrm{ext}}$")
        # ax_phi_w_ext.set_xscale("log")
        ax_lambda_X.plot(self.times, self.lambda_X_arr, lw=2, color='darkviolet')
        ax_lambda_X.set_ylabel("$\\lambda_{X}$")
        ax_a.plot(self.times, self.a_arr, lw=2, color='darkgoldenrod')
        ax_a.set_ylabel("$a$")
        ax_a.set_xlabel("$t$")
        ax_m.plot(self.times, self.m_arr, lw=2, color='firebrick')
        ax_m.set_ylabel("$m$")
        ax_m.set_xlabel("$t$")
        fig_resp.savefig(f"{self.plot_path}/responses{self.suffix}.png", bbox_inches="tight")

    def plot_t_tau(self):
        fig_tau, ax_tau = plt.subplots(nrows=1, ncols=1, figsize=(8, 10 / 3))
        ax_tau.plot(np.linspace(0, self.N_time * self.delta_tau, len(self.times)), self.times, lw=2,
                    color='darkviolet')
        ax_tau.set_ylabel("$t$")
        ax_tau.set_xlabel("$\\tau$")
        ax_tau.set_yscale("log")
        fig_tau.savefig(f"{self.plot_path}/tau.png", bbox_inches="tight")

    def plot_averages(self):
        # Create figure for various averages over time
        fig_avgs, ax_all = plt.subplots(nrows=2, ncols=2, figsize=(12, 6), sharex=True)

        # Plot all averages on different axes
        ax_all[0][0].plot(self.times, self.phi_w_avg_arr, lw=2,
                          color="mediumblue")
        ax_all[0][0].set_ylabel("$\\overline{\\phi_{w}}$")
        ax_all[0][1].plot(self.times, self.phi_m_avg_arr, lw=2,
                          color="red")
        ax_all[0][1].set_ylabel("$\\overline{\\phi_{m}}$")
        ax_all[1][0].plot(self.times, self.J_avg_arr, lw=2,
                          color="green")
        ax_all[1][0].set_ylabel("$\\overline{J}$")
        ax_all[1][1].plot(self.times, self.G_avg_arr, lw=2,
                          color="darkviolet")
        ax_all[1][1].set_ylabel("$\\overline{G}$")
        ax_all[1][0].set_xlabel("$t$")
        ax_all[1][1].set_xlabel("$t$")
        if self.log_time:
            ax_all[1][0].set_xscale("log")
            ax_all[1][1].set_xscale("log")
        plt.subplots_adjust(hspace=0.3, wspace=0.4)
        fig_avgs.savefig(f"{self.plot_path}/averages{self.suffix}.png", bbox_inches="tight")

    def save_responses_and_averages(self):
        if self.saving[0]:
            # Save various time-dependent variables to a dataframe
            response_df = pd.DataFrame({"Time": self.times, "a": self.a_arr, "phi_w_ext": self.phi_w_ext_arr,
                                        "lambda_X": self.lambda_X_arr, "m": self.m_arr, "phi_w_bar": self.phi_w_avg_arr,
                                        "phi_m_bar": self.phi_m_avg_arr, "J_bar": self.J_avg_arr,
                                        "G_bar": self.G_avg_arr})
            response_df.to_csv(f"{self.data_path}/_responses.csv")

    def save_t_crit_vals(self):
        """Saving t_crit values
        """
        t_crit_path = f"{self.data_path}/t_crit.csv"
        if not os.path.exists(t_crit_path):
            t_crit_df = pd.DataFrame(columns=["sim_id", "phi_n0", "Da_w", "Da_m", "t_crit"])
        else:
            t_crit_df = pd.read_csv(f"{self.data_path}/t_crit.csv", index_col=0)
        self.t_crit = self.t_fl
        t_crit_df.loc[len(t_crit_df)] = [self.sim_id, self.phi_n0_num,
                                         self.Da_w_num, self.Da_m_num, self.t_crit]
        t_crit_df.to_csv(f"{self.data_path}/t_crit.csv")
