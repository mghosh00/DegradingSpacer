"""A class to represent a physical quantity.
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from warnings import simplefilter

from fenics import *

simplefilter(action="ignore", category=pd.errors.PerformanceWarning)


class Quantity:
    """Class to represent a physical quantity.
    """

    def __init__(self, name: str, cmap_name: str, pos: int,
                 mesh: Mesh = None, expression: Expression = None,
                 cmap_bounds: tuple = (0.3, 1.0), log: bool = False):
        """Initializer

        :param name: The name of the quantity.
        :param cmap_name: The colourmap name for the plots.
        :param pos: The position on the plot.
        :param mesh: The current mesh of interest.
        :param expression: An optional expression for the quantity (if it is known).
        :param cmap_bounds: Where the colourmap bounds (between 0 and 1) are.
        """
        self._name = name
        whole_map = mpl.colormaps[cmap_name]
        self.cmap = mpl.colors.LinearSegmentedColormap.from_list(f"{cmap_name}_subset",
                                                                 whole_map(np.linspace(
                                                                     cmap_bounds[0], cmap_bounds[1], 100)))
        self._pos = pos
        self._mesh = mesh
        self.plotting_mesh = None
        self._expression = expression
        self.f = None
        self.plotting_f = None
        self.u = None
        # self.create_functions_from_mesh(mesh)
        self.interpolate()
        self.ax = None
        self._bcs = []
        self.df = None
        self.cylinder_df = None
        self._log = log
        self.XX = None
        self.RR = None

    def create_functions_from_mesh(self, mesh):
        """Provided the mesh is not None, we define the function space, solution,
        test function and solution at previous timestep here, every time the mesh
        is reset. Before we do this, we store the current solution as a numpy array.

        :param mesh: The new mesh
        """
        if mesh is not None:
            if self.f is not None:
                _, self.array = self.fenics_to_numpy(self._mesh, self.f)
            self.V = FunctionSpace(mesh, FiniteElement("Lagrange", interval, 1))
            self.f = Function(self.V)
            self.v = TestFunction(self.V)
            self.u_old = Function(self.V)
            self.u = self.f

    def set_sym_functions(self, u: None, v: None, u_old: None):
        """If we wish to set the functions manually, we can set these using the
        above parameters.

        :param u: The function.
        :param v: The test function.
        :param u_old: The old function (at previous timestep).
        """
        if u is not None:
            self.u = u
        if v is not None:
            self.v = v
        if u_old is not None:
            self.u_old = u_old

    def initialise_dataframe(self, x_array: np.array):
        """Initialises the dataframe (storing the time history of the quantity)
        with the x-coordinate. This is to save reading and writing to a .csv
        every timestep.

        :param x_array: The domain.
        """
        self.df = pd.DataFrame({"x": x_array})

    def initialise_dataframe_2D(self, X_array: np.array, R_array: np.array):
        """Initialises the dataframe (storing the time history of the quantity)
        with the X-coordinate and R-coordinate. This is to save reading and writing to a .csv
        every timestep.

        :param X_array: initial X-coordinates.
        :param R_array: initial R-coordinates.
        """
        self.cylinder_df = pd.DataFrame(columns=["X", "R"])
        num_X, num_R = len(X_array), len(R_array)
        self.cylinder_df["X"] = np.repeat(X_array, num_R)
        self.cylinder_df["R"] = np.tile(R_array, num_X)

    def interpolate(self):
        """If there is a valid expression, interpolate this onto the function space.
        """
        if self._expression is not None:
            self.f = interpolate(self._expression, self.V)
            _, self.array = self.fenics_to_numpy(self._mesh, self.f)

    def bind_ic(self, ic):
        """Binds an initial condition to the function.

        :param ic: The np array, Constant or Expression representing the initial
        condition.
        """
        if isinstance(ic, np.ndarray):
            self.u.vector().set_local(ic)
        else:
            self.u.interpolate(ic)
        self.u_old.assign(self.u)
        _, self.array = self.fenics_to_numpy(self._mesh, self.u)

    def solve(self, weak_form: Function):
        """Solves the quantity one step forward in time for the given weak form.

        :param weak_form: The given expression for the numerical solver.
        """
        # Define the Jacobian, problem and solver
        jacobian = derivative(weak_form, self.u)
        problem = NonlinearVariationalProblem(weak_form, self.u, self._bcs, jacobian)
        solver = NonlinearVariationalSolver(problem)

        # Solve the problem
        solver.solve()

        # Update the old solution
        self.u_old.assign(self.u)

    def fenics_to_numpy(self, _mesh: Mesh, f: Function):
        """Converts a FEniCS function to numpy

        :param _mesh: The mesh
        :param f: The function
        :return: The numpy arrays for the coordinates and function
        """
        if self.XX is None or isinstance(f, np.ndarray):
            mesh_array = _mesh if isinstance(_mesh, np.ndarray) else np.array(_mesh.coordinates())
            f_array = f if isinstance(f, np.ndarray) else f.compute_vertex_values(_mesh)
        else:
            mesh_array = self.XX
            f_array = np.zeros_like(mesh_array)
            for i in range(self.XX.shape[0]):
                for j in range(self.XX.shape[1]):
                    f_array[i, j] = f(self.XX[i, j], self.RR[i, j])
        return mesh_array, f_array

    def get_average(self):
        """Calculates the average value of the quantity across the domain.

        :return: The float average value.
        """
        _, q_array = self.fenics_to_numpy(self._mesh, self.f)
        if self._log:
            q_array = np.exp(q_array)
        return np.mean(q_array)

    def plot(self, norm: mpl.colors.Normalize, time: float,
             save_data: bool = False, save_2D: bool = False, plot_coord: str = 'xi',
             label: str = None, X_fixed: float = None, R_fixed: float = None):
        """Plots the curve at the current timepoint (dictated by the col_val).

        :param norm: A normalising function for the colorscale.
        :param time: A float for the current timepoint.
        :param save_data: Whether we save the data or not.
        :param save_2D: Whether we save the 2D data or not.
        :param plot_coord: Which spatial coordinate we use to plot (xi, r or R).
        :param label: Whether the plot should have a label.
        :param X_fixed: The fixed X-value for the plot (if we plot in R only).
        :param R_fixed: The fixed R-value for the plot (if we plot in X only).
        """
        mesh_array, f_array = self.specify_1D_arr(plot_coord, X_fixed, R_fixed)
        if self._log:
            f_array = np.exp(f_array)
        if save_data:
            diff = len(mesh_array) - len(self.df)
            if diff > 0:
                # In this case, the domain has expanded, so we add new
                # rows of NaNs to the *beginning* of the dataframe.
                nan_rows = np.empty((diff, len(self.df.columns)))
                nan_rows[:] = np.nan
                new_df = pd.DataFrame(nan_rows, columns=self.df.columns)
                df = pd.concat([new_df, self.df], ignore_index=True)
                df[plot_coord] = mesh_array
            self.df[time] = f_array
        if save_2D:
            mesh_array, f_2D = self.fenics_to_numpy(self._mesh, self.f)
            f_2D_flattened = f_2D.flatten()
            self.cylinder_df[time] = f_2D_flattened
        if self.ax:
            line = self.ax.plot(mesh_array, f_array, color=self.cmap(norm(time)),
                                label=label)
            return line

    def specify_1D_arr(self, plot_coord: str = 'xi', X_fixed: float = None,
                       R_fixed: float = None):
        """Isolates a 1D array from a 2D array used for plotting. For example,
        if we wish to plot the fixed disk with X = 1/2.

        :param plot_coord: The plotting coordinate we use.
        :param X_fixed: The fixed value of X (if any).
        :param R_fixed: The fixed value of R (if any).
        :return: The mesh array and f array to be plotted.
        """
        full_mesh, full_f = self.fenics_to_numpy(self._mesh, self.f)
        if X_fixed is None:
            if R_fixed is None:
                if plot_coord == "r" and self.plotting_f is not None:
                    return self.plotting_mesh, self.plotting_f
                else:
                    return full_mesh, full_f
        num_X, num_R = self.XX.shape[0], self.XX.shape[1]
        if X_fixed is None:
            R_index = int(R_fixed * num_R)
            return np.linspace(0, 1, num_X), full_f[:, R_index]
        if R_fixed is None:
            X_index = int(X_fixed * num_X)
            return np.linspace(0, 1, num_R), full_f[X_index, :]
        else:
            raise ValueError("Cannot fix both X and R values")

    def label_plot(self, title, x_label='', y_label='name', label_size=None):
        """Label the plot for the quantity.

        :param x_label: Standard x_label.
        :param title: Title for subplot.
        :param y_label: Optional title (will just be the name of quantity otherwise).
        :param label_size: Text size (optional).
        """
        self.ax.set_xlabel(x_label, fontsize=label_size)
        self.ax.set_ylabel(y_label if y_label != 'name' else self._name, fontsize=label_size)
        self.ax.set_title(title)

    @staticmethod
    def plot_quantities(quantities, norm: mpl.colors.Normalize,
                        time: float, save_list: list[bool] = None, save_2D_list: list[bool] = None,
                        plot_coord: str = 'xi', X_fixed: float = None,
                        R_fixed: float = None):
        """Plots multiple quantities at the given time.

        :param quantities: The list of quantities.
        :param norm: The norm to be applied.
        :param time: The current timepoint.
        :param save_list: Whether we save (choice for each quantity).
        :param save_2D_list: Whether we save the 2D data.
        :param plot_coord: Which spatial coordinate we use to plot (xi, x or X).
        """
        lines = []
        save_list = [False] * len(quantities) if save_list is None else save_list
        save_2D_list = [False] * len(quantities) if save_2D_list is None else save_2D_list

        for i, quantity in enumerate(quantities):
            line = quantity.plot(norm, time, save_list[i], save_2D_list[i],
                                 plot_coord=plot_coord, X_fixed=X_fixed, R_fixed=R_fixed)
            lines.append(line)

        return lines

    @staticmethod
    def write_to_csv(quantities, saving: list[bool], filenames: list[str], df_2D: bool = False):
        """Writes the df of each quantity to a .csv file.
        """
        for i in range(len(quantities)):
            if saving[i]:
                if df_2D:
                    quantities[i].cylinder_df.to_csv(filenames[i])
                else:
                    quantities[i].df.to_csv(filenames[i])

    def add_bc(self, bc):
        """Stores a boundary condition in the bcs list.

        :param bc: The boundary condition.
        """
        self._bcs.append(bc)

    def set_ax(self, ax):
        """Stores the ax from a figure

        :param ax: The new ax.
        """
        self.ax = ax

    @staticmethod
    def set_axs(quantities, axs):
        """Sets axes for a number of quantities.

        :param quantities: A list of Quantities.
        :param axs: A list of Axes.
        """
        for i in range(len(quantities)):
            quantities[i].set_ax(axs[i])

    def annotate_panel(self, fig: plt.Figure, norm: mpl.colors.Normalize,
                       xlabel: str, ylabel: str = "name", tlabel: str = "$t$", title: str = None,
                       ymin: float = None, ymax: float = None, colourbar: bool = True):
        """Sets up the colorbar for an axis and sets up the labels.

        :param fig: The overall figure object.
        :param norm: The Normalize object.
        :param xlabel: The x label.
        :param ylabel: The y label.
        :param tlabel: The t label.
        :param title: The optional title of the panel.
        :param ymin: The optional minimum value of the quantity (for all time).
        :param ymax: The optional maximum value of the quantity (for all time).
        :param colourbar: Whether we want to include a colourbar or not.
        """
        if colourbar:
            fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=self.cmap),
                         orientation='vertical',
                         label=tlabel, ax=self.ax)
        self.label_plot(x_label=xlabel, y_label=ylabel, title=title)
        if ymin and ymax:
            self.ax.set_ylim(ymin, ymax)

    @staticmethod
    def annotate_plots(quantities, fig, norm, xlabel, ylabel="name", tlabel="$t$", titles=None,
                       mins=None, maxes=None, colourbar=True):
        """Sets up colorbars and labels for a list of quantities.

        :param quantities: The list of quantities.
        :param fig: The overall figure object.
        :param norm: The Normalize object.
        :param xlabel: The x label.
        :param ylabel: The y label.
        :param tlabel: The t label.
        :param titles: The optional titles of the panels.
        :param mins: The optional minimal values of the quantities (for all time).
        :param maxes: The optional maximal values of the quantities (for all time).
        :param colourbar: Whether we want to have a colourbar or not.
        """
        if titles is None:
            titles = [None] * len(quantities)
        if mins is None:
            mins = [None] * len(quantities)
        if maxes is None:
            maxes = [None] * len(quantities)
        for i, quantity in enumerate(quantities):
            quantity.annotate_panel(fig, norm, xlabel, ylabel, tlabel, titles[i],
                                    mins[i], maxes[i], colourbar)

    def __str__(self):
        return self._name
