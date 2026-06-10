"""
This Python code solves the following nonlinear, nondimensional general system for a
degrading hydrogel cylinder being compressed axially and expanding radially.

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

# Define classes for the centre line, curved shell and left and right circular
# faces
class Centre(SubDomain):
    def inside(self, x, on_boundary):
        return near(x[1], 0) and on_boundary


class OuterSurface(SubDomain):
    def inside(self, x, on_boundary):
        return near(x[1], 1) and on_boundary


class LeftFace(SubDomain):
    def inside(self, x, on_boundary):
        return near(x[0], 0) and on_boundary


class RightFace(SubDomain):
    def inside(self, x, on_boundary):
        return near(x[0], 1) and on_boundary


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
        self.N_X = self.params["comp"]["N_X"]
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

        # Aspect ratio, delta
        self.delta = Constant(L / A)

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

        # First-order reaction rate
        k = Constant(self.params["phys"]["k"])
        h = Constant(self.params["phys"]["h"])
        t_deg = 86400 / (k * h) # k and h lead to a timescale in days, we wish to scale to seconds

        # Diffusive coefficients for water and degraded monomer
        D_w = Constant(self.params["phys"]["D_w"])
        D_m = Constant(self.params["phys"]["D_m"])

        # Damkohler numbers in axial direction
        self.Da_w = L ** 2 / (t_deg * D_w)
        self.Da_m = L ** 2 / (t_deg * D_m)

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
        alpha_hat = alpha * L / self.params["ibcs"]["G_0"]
        self.alpha_hat = Constant(alpha_hat)

        # Initial axial stretch (can be worked out from boundary and initial conditions)
        lambda_X0 = scipy.optimize.fsolve(Simulation.lambda_X0_RHS, np.array([1.0]), (alpha_hat))[0]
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

        # Whether we allow diffusion through the circular faces or not
        if "X_diffusion" in self.params["phys"]:
            self.X_diffusion = self.params["phys"]["X_diffusion"]
        else:
            self.X_diffusion = 0

        self.X = Expression('x[0]', degree=1)
        self.R = Expression('x[1]', degree=1)

        self.phi_n0_num, self.phi_m0_num, self.v_hat_num = self.nums(self.phi_n0, self.phi_m0, self.v_hat)
        self.Da_w_num, self.Da_m_num, self.G_0_hat_num = self.nums(self.Da_w, self.Da_m, self.G_0_hat)
        self.gamma_num, self.chi_0_num = self.nums(self.gamma, self.chi_0)
        self.alpha_hat_num, self.lambda_X0_num = self.nums(self.alpha_hat, self.lambda_X0)
        self.r_deg_num, self.beta_0_num, self.delta_num =  self.nums(self.r_deg, self.beta_0, self.delta)
        self.xi_0_num, self.P_infinity_0_num = self.nums(self.xi_0, self.P_infinity_0)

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

    @staticmethod
    def lambda_X0_RHS(_x, *args):
        _lambda_X0 = float(_x[0])
        _alpha_hat = args[0]
        return _lambda_X0 ** 3 + _alpha_hat * _lambda_X0 ** 2 - 1

    def assign_mu_w_ext(self):
        """If we wish the external chemical potential to match the initial chemical potential
        in the gel, then we use this method to calculate this potential and assign it.
        """
        phi_w0 = 1 - self.phi_n0_num - self.phi_m0_num
        self.mu_w_ext_num = ((1 / self.lambda_X0_num - 1) * self.G_0_hat_num + np.log(phi_w0)
                             + (1 - phi_w0) * (1 + self.chi_0_num * (1 - phi_w0)) - self.v_hat_num * self.phi_m0_num)
        self.mu_w_ext = Constant(self.mu_w_ext_num)

    @staticmethod
    def nums(*constants: Constant):
        return tuple([float(constant(0.0)) for constant in constants])

    def create_mesh(self):
        """
        Create the mesh and function space.
        """

        self.mesh = RectangleMesh(Point(0.0, 0.0), Point(1.0, 1.0), self.N_X, self.N_R)

        # get the X and R coordinates
        self.X = SpatialCoordinate(self.mesh)[0]
        self.R = SpatialCoordinate(self.mesh)[1]
        self.X_arr = np.linspace(0, 1, self.N_X + 1)
        self.R_arr = np.linspace(0, 1, self.N_R + 1)
        self.XX, self.RR = np.meshgrid(self.X_arr, self.R_arr)

        # Set up function space
        P2 = FiniteElement("CG", self.mesh.ufl_cell(), 2)

        # For vars eta_J, eta_JXR, eta_Theta, eta_xX, eta_xR, eta_rX, eta_rR, p,
        # phi_w, phi_m, x, r, sigma_XX, sigma_XR, sigma_RR, sigma_TT, zeta, mu_w
        element = MixedElement([P2] * 18)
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
                                        delta_tau=self.delta_tau, N_time=self.N_time, domain=self.mesh)((0.0, 0.0)))

    def fenics_to_numpy(self, *fns: Function):
        """Converts a FEniCS function to numpy

        :param fns: The functions
        :return: The numpy arrays for the coordinates and function
        """
        mesh_array = self.XX
        f_arrays = []
        for f in fns:
            if isinstance(f, np.ndarray):
                f_arrays.append(f)
            else:
                f_array = np.zeros_like(mesh_array)
                for i in range(mesh_array.shape[0]):
                    for j in range(mesh_array.shape[1]):
                        f_array[i, j] = f(self.XX[i, j], self.RR[i, j])
                f_arrays.append(f.T)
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

        eta_J = Quantity("$J$", "Greens", 0, self.mesh, log=True)
        eta_JXR = Quantity("$J_{XR}$", "cividis_r", 1, self.mesh, log=True)
        eta_Theta = Quantity("$\\lambda_{\\Theta}$", "cividis", 2, self.mesh, log=True)
        eta_xX = Quantity("$x_X$", "Greens", 3, self.mesh, log=True)
        eta_xR = Quantity("$x_R$", "Greens", 4, self.mesh, log=True)
        eta_rX = Quantity("$r_X$", "Greens", 5, self.mesh, log=True)
        eta_rR = Quantity("$r_R$", "Greens", 6, self.mesh, log=True)
        p = Quantity("$p$", "Oranges", 7, self.mesh)
        phi_w = Quantity("$\\phi_{w}$", "Blues", 8, self.mesh)
        phi_m = Quantity("$\\phi_{m}$", "Reds", 9, self.mesh)
        x = Quantity("$x$", "magma", 10, self.mesh)
        r = Quantity("$r$", "inferno", 11, self.mesh)
        sigma_XX = Quantity("$\\sigma_{XX}$", "plasma", 12, self.mesh)
        sigma_XR = Quantity("$\\sigma_{XR}$", "spring", 13, self.mesh)
        sigma_RR = Quantity("$\\sigma_{RR}$", "summer", 14, self.mesh)
        sigma_TT = Quantity("$\\sigma_{\\Theta\\Theta}$", "autumn", 15, self.mesh)
        zeta = Quantity("$\\zeta$", "BuPu", 16, self.mesh)
        mu_w = Quantity("$\\mu_w$", "YlOrBr", 17, self.mesh)
        # These quantities are just for plotting purposes
        phi_n = Quantity("$\\phi_{n}$", "RdPu", 18, self.mesh)
        G = Quantity("$G(\\zeta)$", "Purples", 19, self.mesh)
        mu_m = Quantity("$\\mu_m$", "Greys", 20, self.mesh)
        self.quantities = {"eta_J": eta_J, "eta_JXR": eta_JXR, "eta_Theta": eta_Theta, "eta_xX": eta_xX,
                           "eta_xR": eta_xR, "eta_rX": eta_rX, "eta_rR": eta_rR, "p": p, "phi_w": phi_w, "phi_m": phi_m,
                           "x": x, "r": r, "sigma_XX": sigma_XX, "sigma_XR": sigma_XR, "sigma_RR": sigma_RR,
                           "sigma_TT": sigma_TT, "zeta": zeta, "mu_w": mu_w, "phi_n": phi_n, "G": G, "mu_m": mu_m}
        q_names_plotting = list(self.quantities.keys())
        q_names_solving = q_names_plotting[:-3]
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

        for i in range(len(q_names_solving)):
            q_name = q_names_solving[i]
            self.quantities[q_name].set_sym_functions(self.fn_dict[q_name], self.test_fn_dict[q_name],
                                                      self.old_fn_dict[q_name])

            # Associate functions with "f" values (used in plotting/recording)
            self.quantities[q_name].f = f_tuple[i]
            self.quantities[q_name].XX = self.XX
            self.quantities[q_name].RR = self.RR
        phi_n.f = np.full((self.N_R + 1, self.N_X + 1), self.phi_n0_num)
        phi_n.XX, phi_n.RR = self.XX, self.RR
        # G is initially spatially uniform
        G.f = np.full((self.N_R + 1, self.N_X + 1), 1)
        G.XX, G.RR = self.XX, self.RR
        mu_m.f = np.full((self.N_R + 1, self.N_X + 1), np.nan)
        mu_m.XX, mu_m.RR = self.XX, self.RR

    def create_initial_conditions(self):
        """Sets up the initial conditions of the simulation.

        :return: A FEniCS function containing the initial conditions.
        """
        # ICs for eta_J, eta_JXR, eta_Theta, eta_xX, eta_xR, eta_rX, eta_rR, p,
        # phi_w, phi_m, x, r, sigma_XX, sigma_XR, sigma_RR, sigma_TT, zeta, mu_w
        ics = ("0.0", "0.0", "0.0", "0.0", "0.0", "0.0", "0.0", "0.0",
               "1 - phi_n0 - phi_m0", "phi_m0", "x[0]", "x[1]", "0.0", "0.0", "0.0", "0.0", "0.0", "0.0")
        return Expression(ics, degree=1, phi_n0=self.phi_n0, phi_m0=self.phi_m0)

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

        # Define the boundary conditions at the four boundaries
        centre = Centre()
        centre.mark(self.markers, 1)
        outer_surface = OuterSurface()
        outer_surface.mark(self.markers, 2)
        left_face = LeftFace()
        left_face.mark(self.markers, 3)
        right_face = RightFace()
        right_face.mark(self.markers, 4)
        self.ds = Measure('ds', domain=self.mesh, subdomain_data=self.markers,
                          metadata={"quadrature_degree": 4})
        bcs = []

        # Water matching external chemical potential on outer surface
        bc_outer_mu_w = DirichletBC(self.V.sub(17), self.mu_w_ext, self.markers, 2)
        bcs.append(bc_outer_mu_w)

        # Water matching external chemical potential at both circular faces. This is only
        # implemented if we wish to apply this BC
        if self.X_diffusion:
            bc_left_mu_w = DirichletBC(self.V.sub(17), self.mu_w_ext, self.markers, 3)
            bcs.append(bc_left_mu_w)
            bc_right_mu_w = DirichletBC(self.V.sub(17), self.mu_w_ext, self.markers, 4)
            bcs.append(bc_right_mu_w)

        # No monomer on outer surface
        bc_outer_phi_m = DirichletBC(self.V.sub(9), 0.0, self.markers, 2)
        bcs.append(bc_outer_phi_m)

        # No monomer at both circular faces. This is only implemented if we wish to apply this BC
        if self.X_diffusion:
            bc_left_phi_m = DirichletBC(self.V.sub(9), 0.0, self.markers, 3)
            bcs.append(bc_left_phi_m)
            bc_right_phi_m = DirichletBC(self.V.sub(9), 0.0, self.markers, 4)
            bcs.append(bc_right_phi_m)

        # No shear stress on all external boundaries
        bc_outer_sigma_XR = DirichletBC(self.V.sub(13), 0.0, self.markers, 2)
        bcs.append(bc_outer_sigma_XR)
        bc_left_sigma_XR = DirichletBC(self.V.sub(13), 0.0, self.markers, 3)
        bcs.append(bc_left_sigma_XR)
        bc_right_sigma_XR = DirichletBC(self.V.sub(13), 0.0, self.markers, 4)
        bcs.append(bc_right_sigma_XR)

        # No radial stress at outer curved surface
        bc_outer_sigma_RR = DirichletBC(self.V.sub(14), 0.0, self.markers, 2)
        bcs.append(bc_outer_sigma_RR)

        # Fixed centre line condition on r
        bc_centre_r = DirichletBC(self.V.sub(11), 0.0, self.markers, 1)
        bcs.append(bc_centre_r)

        # Compressive axial stress. This will be updated each timestep (the only boundary
        # condition for which this is true)
        bc_left_sigma_XX = DirichletBC(self.V.sub(12), -self.alpha_hat_num, self.markers, 3)
        bcs.append(bc_left_sigma_XX)
        bc_right_sigma_XX = DirichletBC(self.V.sub(12), -self.alpha_hat_num, self.markers, 4)
        bcs.append(bc_right_sigma_XX)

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
        _mu_m_arr = (self.G_0_hat_num * _p_arr / self.v_hat_num + np.log(_phi_m_arr) + 1 - _phi_m_arr -
                     _phi_w_arr / self.v_hat_num * (1 + self.chi_0_num * (1 - _phi_w_arr)))
        return _mu_w_arr, _mu_m_arr

    def calculate_a(self, _eta_Theta_arr):
        """Calculate a(X), the current radius at the outer boundary.

        :param _eta_Theta_arr: The current log-stretch eta_Theta.
        :return: The radius of the cylinder along the X-axis.
        """
        return np.exp(_eta_Theta_arr[:, -1])

    def calculate_m(self, _phi_w, _eta_J):
        """Calculates the (dimensionless) mass of the hydrogel at a specific timepoint.

        :param _phi_w: The water volume fraction.
        :param _eta_J: The log-Jacobian.
        :return: The mass of the gel.
        """
        m = 2 / self.rho_0 * assemble(self.R * (_phi_w * self.rho_w + (1 - _phi_w) * self.rho_p) * exp(_eta_J) * dx)
        return float(m)

    def prepare_figure(self, short_quants, nrows, ncols, X_fixed=None, R_fixed=None):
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

        plotting_arr = self.X_arr if R_fixed else self.R_arr
        for quantity in self.plotting_quants:
            quantity.initialise_dataframe(plotting_arr)

        Quantity.plot_quantities(self.plotting_quants, self.norm, t_colorbar_init, self.saving,
                                 X_fixed=X_fixed, R_fixed=R_fixed)

    def create_weak_form(self, p_and_b: bool):
        """Creates the weak form for the simulation. To be overridden by a user.

        :return: The weak form object.
        """
        dx = Measure("dx", domain=self.mesh, metadata={"quadrature_degree": 4})
        qs = self.quantities
        eta_J, eta_JXR, eta_Theta, eta_xX, eta_xR, eta_rX, eta_rR = (qs["eta_J"], qs["eta_JXR"], qs["eta_Theta"],
                                                                     qs["eta_xX"], qs["eta_xR"], qs["eta_rX"],
                                                                     qs["eta_rR"])
        p, phi_w, phi_m, x, r, zeta, mu_w = (qs["p"], qs["phi_w"], qs["phi_m"], qs["x"],
                                             qs["r"], qs["zeta"], qs["mu_w"])
        sigma_XX, sigma_XR, sigma_RR, sigma_TT = qs["sigma_XX"], qs["sigma_XR"], qs["sigma_RR"], qs["sigma_TT"]

        # Network volume fraction
        phi_n = 1 - phi_w.u - phi_m.u

        # define the time derivatives
        dphi_w_dt = (phi_w.u - phi_w.u_old) / self.delta_t
        dphi_m_dt = (phi_m.u - phi_m.u_old) / self.delta_t
        dzeta_dt = (zeta.u - zeta.u_old) / self.delta_t
        deta_J_dt = (eta_J.u - eta_J.u_old) / self.delta_t

        # Shear modulus and volume loss fraction
        G = self.compute_G(zeta.u)
        dG_dzeta = self.compute_dG_dzeta(zeta.u)
        f_vol = self.compute_f_vol(zeta.u)
        df_vol_dzeta = self.compute_df_vol_dzeta(zeta.u)

        # Find intermediate expressions for the derivatives of chemical potentials
        phi_w_dmu_w_dX = (phi_w.u * self.G_0_hat * p.u.dx(0) + (1 - phi_w.u) * phi_w.u.dx(0)
                          - 2 * self.chi_0 * phi_w.u * (1 - phi_w.u) * phi_w.u.dx(0)
                          - self.v_hat * phi_w.u * phi_m.u.dx(0))
        phi_w_dmu_w_dR = (phi_w.u * self.G_0_hat * p.u.dx(1) + (1 - phi_w.u) * phi_w.u.dx(1)
                          - 2 * self.chi_0 * phi_w.u * (1 - phi_w.u) * phi_w.u.dx(1)
                          - self.v_hat * phi_w.u * phi_m.u.dx(1))
        phi_m_dmu_m_dX = (phi_m.u * self.G_0_hat * p.u.dx(0) / self.v_hat + (1 - phi_m.u) * phi_m.u.dx(0)
                          - self.chi_0 / self.v_hat * phi_m.u * (1 - 2 * phi_w.u) * phi_w.u.dx(0)
                          - phi_m.u * phi_w.u.dx(0) / self.v_hat)
        phi_m_dmu_m_dR = (phi_m.u * self.G_0_hat * p.u.dx(1) / self.v_hat + (1 - phi_m.u) * phi_m.u.dx(1)
                          - self.chi_0 / self.v_hat * phi_m.u * (1 - 2 * phi_w.u) * phi_w.u.dx(1)
                          - phi_m.u * phi_w.u.dx(1) / self.v_hat)

        # Define intermediate expressions for the diffusive fluxes
        # Water flux
        Diff_phi_w_X = ((self.delta ** 3 * exp(2 * eta_xR.u) + self.delta * exp(2 * eta_rR.u)) * phi_w_dmu_w_dX -
                        (self.delta * exp(eta_rX.u + eta_rR.u) + self.delta ** 3 * exp(eta_xX.u + eta_xR.u)) * phi_w_dmu_w_dR)
        Diff_phi_w_R = (-(exp(eta_rX.u + eta_rR.u) + self.delta ** 2 * exp(eta_xX.u + eta_xR.u)) * phi_w_dmu_w_dX +
                        (self.delta ** 2 * exp(2 * eta_xX.u) + exp(2 * eta_rX.u)) * phi_w_dmu_w_dR)
        Diff_phi_w = as_vector((Diff_phi_w_X, Diff_phi_w_R))
        # Monomer flux
        Diff_phi_m_X = ((self.delta ** 3 * exp(2 * eta_xR.u) + self.delta * exp(2 * eta_rR.u)) * phi_m_dmu_m_dX -
                        (self.delta * exp(eta_rX.u + eta_rR.u) + self.delta ** 3 * exp(eta_xX.u + eta_xR.u)) * phi_m_dmu_m_dR)
        Diff_phi_m_R = (-(exp(eta_rX.u + eta_rR.u) + self.delta ** 2 * exp(eta_xX.u + eta_xR.u)) * phi_m_dmu_m_dX +
                        (self.delta ** 2 * exp(2 * eta_xX.u) + exp(2 * eta_rX.u)) * phi_m_dmu_m_dR)
        Diff_phi_m = as_vector((Diff_phi_m_X, Diff_phi_m_R))

        """
        Define the weak form
        """

        # Weak form for the Jacobian
        Fun_eta_J = self.R * (eta_J.u - eta_JXR.u - eta_Theta.u) * eta_J.v * dx

        # Weak form for the meridian Jacobian
        Fun_eta_JXR = self.R * (exp(eta_JXR.u) - exp(eta_xX.u + eta_rR.u) + exp(eta_xR.u + eta_rX.u)) * eta_JXR.v * dx

        # Weak form for the azimuthal stretch
        Fun_eta_Theta = (self.R * exp(eta_Theta.u) - r.u) * eta_Theta.v * dx

        # Weak forms for the partial derivatives
        Fun_eta_xX = self.R * (exp(eta_xX.u) - x.u.dx(0)) * eta_xX.v * dx
        Fun_eta_xR = self.R * (exp(eta_xR.u) - x.u.dx(1)) * eta_xR.v * dx
        Fun_eta_rX = self.R * (exp(eta_rX.u) - r.u.dx(0)) * eta_rX.v * dx
        Fun_eta_rR = self.R * (exp(eta_rR.u) - r.u.dx(1)) * eta_rR.v * dx

        # Weak form for the pressure
        Fun_p = self.R * (phi_n * exp(eta_J.u) - self.phi_n0 + f_vol) * p.v * dx

        # Weak form for the phi_w equation
        # Fun_phi_w = self.R * (dphi_w_dt * phi_w.v + inner(grad(phi_w.u) * grad(phi_w.v)) / self.Da_w) * dx
        Fun_phi_w = self.R * ((exp(eta_J.u) * dphi_w_dt + exp(eta_J.u) * deta_J_dt * phi_w.u) * phi_w.v +
                              exp(2 * eta_Theta.u - eta_J.u) / (self.delta * self.Da_w) * inner(Diff_phi_w,
                                                                                            grad(phi_w.v))) * dx
        # Note that if we prescribe no flux through the axial boundaries, we pick up two extra terms
        if not self.X_diffusion:
            Fun_phi_w += (self.R * exp(2 * eta_Theta.u - eta_J.u) / (self.delta * self.Da_w) * Diff_phi_w_X * phi_w.v * ds(3) -
                          self.R * exp(2 * eta_Theta.u - eta_J.u) / (self.delta * self.Da_w) * Diff_phi_w_X * phi_w.v * ds(4))

        # Weak form for the phi_m equation
        if p_and_b:
            Fun_phi_m = phi_m.u * phi_m.v * dx
        else:
            # Fun_phi_m = self.R * (dphi_m_dt * phi_m.v + inner(grad(phi_m.u) * grad(phi_m.v)) / self.Da_m) * dx
            Fun_phi_m = self.R * ((exp(eta_J.u) * dphi_m_dt + exp(eta_J.u) * deta_J_dt * phi_m.u
                                   - df_vol_dzeta * dzeta_dt) * phi_m.v +
                                  exp(2 * eta_Theta.u - eta_J.u) / (self.delta * self.Da_m) * inner(Diff_phi_m,
                                                                                                grad(phi_m.v))) * dx
            # Note that if we prescribe no flux through the axial boundaries, we pick up two extra terms
            if not self.X_diffusion:
                Fun_phi_m += (self.R * exp(2 * eta_Theta.u - eta_J.u) / (self.delta * self.Da_m) * Diff_phi_m_X * phi_m.v * ds(3) -
                              self.R * exp(2 * eta_Theta.u - eta_J.u) / (self.delta * self.Da_m) * Diff_phi_m_X * phi_m.v * ds(4))

        # Weak form for the axial stress balance (use to solve the x-coordinate)
        x_stress = as_vector((exp(eta_rR.u) * sigma_XX.u - self.delta * exp(eta_xR.u) * sigma_XR.u,
                             self.delta * exp(eta_xX.u) * sigma_XR.u - exp(eta_rX.u) * sigma_XX.u))
        Fun_x = self.R * exp(eta_Theta.u) * inner(x_stress, grad(x.v)) * dx

        # Weak form for the radial stress balance (use to solve the r-coordinate)
        r_stress = as_vector((exp(eta_rR.u) * sigma_XR.u - self.delta * exp(eta_xR.u) * sigma_RR.u,
                              self.delta * exp(eta_xX.u) * sigma_RR.u - exp(eta_rX.u) * sigma_XR.u))
        Fun_r = (self.R * exp(eta_Theta.u) * inner(r_stress, grad(r.v)) +
                 self.delta * exp(eta_JXR.u) * sigma_TT.u * r.v) * dx

        # Weak form for the axial stress
        Fun_sigma_XX = self.R * (G * phi_n * (exp(2 * eta_xX.u) + self.delta ** 2 * exp(2 * eta_xR.u) - 1) -
                                 (p.u + sigma_XX.u) * (self.phi_n0 - f_vol)) * sigma_XX.v * dx

        # Weak form for the shear stress
        Fun_sigma_XR = self.R * (G * phi_n * (exp(eta_xX.u + eta_rX.u) + self.delta ** 2 * exp(eta_rR.u + eta_xR.u)) -
                                 sigma_XR.u * (self.phi_n0 - f_vol)) * sigma_XR.v * dx

        # Weak form for the radial stress
        Fun_sigma_RR = self.R * (G * phi_n * (exp(2 * eta_rX.u) + self.delta ** 2 * (exp(2 * eta_rR.u) - 1)) -
                                 (p.u + sigma_RR.u) * (self.phi_n0 - f_vol)) * sigma_RR.v * dx
        # Fun_sigma_RR = self.R * sigma_RR.u * sigma_RR.v * dx

        # Weak form for the hoop stress
        Fun_sigma_TT = self.R * (G * phi_n * (exp(2 * eta_Theta.u) - 1)
                                 - (p.u + sigma_TT.u) * (self.phi_n0 - f_vol)) * sigma_TT.v * dx
        # Fun_sigma_TT = self.R * sigma_TT.u * sigma_TT.v * dx

        # Weak form for the zeta equation
        if self.deg:
            Fun_zeta = self.R * (dzeta_dt - 1 + zeta.u +
                                 self.gamma * self.v_hat * (ln(phi_m.u + self.log_tol) + 1) * df_vol_dzeta +
                                 self.gamma * self.G_0_hat * dG_dzeta / 2 *
                                 (exp(2 * eta_xX.u) + exp(2 * eta_rR.u) + self.delta ** 2 * exp(2 * eta_xR.u) +
                                  exp(2 * eta_rX.u) / self.delta ** 2 + exp(2 * eta_Theta.u) - 3 - 2 * eta_J.u)) * zeta.v * dx
        else:
            Fun_zeta = dzeta_dt * zeta.v * dx

        # Weak form for the water chemical potential (for setting boundary condition)
        Fun_mu_w = self.R * (- mu_w.u + self.G_0_hat * p.u + ln(phi_w.u + self.log_tol) +
                             (1 - phi_w.u) * (1 + self.chi_0 * (1 - phi_w.u)) - self.v_hat * phi_m.u) * mu_w.v * dx

        # Combining the weak forms
        Fun = (Fun_eta_J + Fun_eta_JXR + Fun_eta_Theta + Fun_eta_xX + Fun_eta_xR + Fun_eta_rX +
               Fun_eta_rR + Fun_p + Fun_phi_w + Fun_phi_m + Fun_x + Fun_r + Fun_sigma_XX +
               Fun_sigma_XR + Fun_sigma_RR + Fun_sigma_TT + Fun_zeta + Fun_mu_w)
        return Fun

    def solve(self, t1_solns: dict = None, p_and_b: bool = False):
        """Solves the problem using the finite element method.
        """

        # Get quantities and set up some lists
        qs = self.quantities
        eta_J, eta_JXR, eta_Theta, eta_xX, eta_xR, eta_rX, eta_rR = (qs["eta_J"], qs["eta_JXR"], qs["eta_Theta"],
                                                                     qs["eta_xX"], qs["eta_xR"], qs["eta_rX"],
                                                                     qs["eta_rR"])
        p, phi_w, phi_m, x, r, zeta, mu_w = (qs["p"], qs["phi_w"], qs["phi_m"], qs["x"],
                                             qs["r"], qs["zeta"], qs["mu_w"])
        sigma_XX, sigma_XR, sigma_RR, sigma_TT = qs["sigma_XX"], qs["sigma_XR"], qs["sigma_RR"], qs["sigma_TT"]
        phi_n, G, mu_m = qs["phi_n"], qs["G"], qs["mu_m"]
        t_list = [float(self.t((0.0, 0.0)))]
        # Lists of averages to record (phi_w_avg, phi_m_avg, eta_J_avg, G_avg)
        avgs_dict = {"phi_w": [phi_w.get_average()], "phi_m": [phi_m.get_average()],
                     "J": [eta_J.get_average()], "G": [G.get_average()]}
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
            self.t_fl = float(self.t_next((0.0, 0.0)))
            problem = NonlinearVariationalProblem(Fun, self.w, self.bcs, jacobian)
            solver = NonlinearVariationalSolver(problem)
            solver.parameters["nonlinear_solver"] = "newton"
            solver.parameters["newton_solver"]["relaxation_parameter"] = 1.0
            solver.parameters["newton_solver"]["absolute_tolerance"] = 1e-10
            solver.parameters["newton_solver"]["relative_tolerance"] = 1e-9
            print("Time:", np.round(self.t_fl, 3), "It:", n + 1)

            # Solve
            solver.solve()
            eta_J.f, eta_JXR.f, eta_Theta.f, eta_xX.f, eta_xR.f, eta_rX.f, eta_rR.f, p.f, phi_w.f, phi_m.f, x.f, r.f, sigma_XX.f, sigma_XR.f, sigma_RR.f, sigma_TT.f, zeta.f, mu_w.f = self.w.split(deepcopy=True)
            _, phi_w_arr, phi_m_arr, eta_J_arr, zeta_arr, eta_Theta_arr = self.fenics_to_numpy(phi_w.f, phi_m.f, eta_J.f,
                                                                                               zeta.f, eta_Theta.f)

            # Update some variables
            self.t.tau += self.delta_tau
            self.t_next.tau += self.delta_tau
            t_list.append(float(self.t((0.0, 0.0))))
            delta_t_fl = t_list[-1] - t_list[-2]

            # Record some response variables
            m_list.append(self.calculate_m(phi_w.f, eta_J.f))

            phi_n.f = 1 - phi_w_arr - phi_m_arr
            G_arr = self.compute_G(zeta_arr)
            G.f = G_arr
            mu_w.f, mu_m.f = self.calculate_mus(phi_w.f, phi_m.f, p.f, zeta.f)

            # Record various averages
            avgs_dict["phi_w"].append(phi_w.get_average())
            avgs_dict["phi_m"].append(phi_m.get_average())
            avgs_dict["J"].append(eta_J.get_average())
            avgs_dict["G"].append(G.get_average())

            self.w_old.assign(self.w)

            # Change coordinates onto the fixed domain for plotting
            # (phi_w.plotting_f, phi_m.plotting_f, zeta.plotting_f,
            #  eta_J.plotting_f, p.plotting_f, eta_R.plotting_f,
            #  eta_Theta.plotting_f, r.plotting_f, sigma_RR.plotting_f,
            #  sigma_TT.plotting_f, phi_n.plotting_f, G.plotting_f,
            #  mu_w.plotting_f, mu_m.plotting_f) = self.R_t_to_r_t(eta_Theta_arr, phi_w, phi_m, zeta, eta_J, p,
            #                                                      eta_R, eta_Theta, r, sigma_RR, sigma_TT,
            #                                                      phi_n, G, mu_w, mu_m)

            # plot at the current timepoint if needed
            G_min = np.min(G_arr)

            if G_min < 0.0:
                print("Shear modulus has reached zero, exiting...")
                Quantity.plot_quantities(self.plotting_quants, self.norm, self.t_fl, self.saving,
                                         plot_coord=self.plot_coord)
                break
            if np.any(phi_w_arr) > 1.0:
                print("Water fraction has reached 1 on the outer boundary, exiting...")
                Quantity.plot_quantities(self.plotting_quants, self.norm, self.t_fl, self.saving,
                                         plot_coord=self.plot_coord)
                break

            # Update sigma_XX boundary condition
            # CODE GOES HERE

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

    def plot_traces(self, X_fixed, R_fixed):
        """Plots time traces of various quantities.
        """

        # Set up the colorbars and label the plots
        Quantity.annotate_plots(self.plotting_quants, self.fig, self.norm, self.plot_coord_tex)

        # Check plot directory exists
        if not os.path.exists(self.plot_path):
            os.makedirs(self.plot_path)
        # Save figure
        fixed_str = f"X_{X_fixed}".replace(".", "_") if X_fixed else f"R_{R_fixed}".replace(".", "_")
        self.fig.savefig(f"{self.plot_path}/_time_traces_{self.plot_coord}{self.suffix}_2D_{fixed_str}.png",
                         bbox_inches="tight")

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
        fig_resp.savefig(f"{self.plot_path}/responses{self.suffix}_2D.png", bbox_inches="tight")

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
        fig_avgs.savefig(f"{self.plot_path}/averages{self.suffix}_2D.png", bbox_inches="tight")

    def save_responses_and_averages(self):
        if self.saving[0]:
            # Save various time-dependent variables to a dataframe
            response_df = pd.DataFrame({"Time": self.times, "m": self.m_arr, "phi_w_bar": self.phi_w_avg_arr,
                                        "phi_m_bar": self.phi_m_avg_arr, "J_bar": self.J_avg_arr,
                                        "G_bar": self.G_avg_arr})
            response_df.to_csv(f"{self.data_path}/_responses_2D.csv")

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
