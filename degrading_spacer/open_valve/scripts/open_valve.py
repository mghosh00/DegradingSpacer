"""
In this file, we consider a degrading gel constrained to a tube with a weight on top and a valve
below, which lets fluid out. We have analytical expressions in time for the Jacobian, network
volume fraction and hydrostatic pressure. We plot these and investigate parameter space.
"""

import json

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd

mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams.update({'font.size': 18})
plt.rcParams['text.usetex'] = True

# Reading in our parameters
trial = "paper"
sub_trial = "default"
middle_path = f"{trial}/{sub_trial}"
param_file = open(f"resources/{middle_path}/params.json")
params = json.load(param_file)

# Defining nondimensional constants
p_s = params["phys"]["rho_s"] * params["phys"]["g"] * params["phys"]["b"]
G_0_hat = params["phys"]["G_0"] / p_s
alpha_arr = np.linspace(0, 2, 10000)

# The dimensional fluxes
Q_arr = params["phys"]["k"] * np.pi * params["phys"]["A"] ** 2 * params["phys"]["H"] * alpha_arr

# Defining the dimensionless time array, volume-loss fraction and shear modulus
times = np.linspace(0, np.log(3), params["comp"]["N_time"])
zeta = 1 - np.exp(-times)
beta = params["phys"]["beta_0"] * (1 - params["phys"]["r_deg"] + (1 - zeta) * params["phys"]["r_deg"])
sqrt, sqrt_0 = np.sqrt(1/beta - 3/4), np.sqrt(1/params["phys"]["beta_0"] - 3/4)
f_vol = params["phys"]["phi_n0"] * (-1/2 + sqrt) ** 4
G = (1/2 + sqrt) * (3/2 - sqrt) ** 3 / (1/2 + sqrt_0) / (3/2 - sqrt_0) ** 3

# Setting up functions for each of the outputs (Jacobian, network volume fraction and ND pressure)
J = lambda alpha: 1 - alpha * times
phi_n = lambda alpha: (params["phys"]["phi_n0"] - f_vol) / (1 - alpha * times)
p = lambda alpha: G_0_hat * G * alpha * times * (alpha * times - 2) / (1 - alpha * times) + 1

# Calculating parameter space outputs
j_end_arr = np.array([np.argmax(phi_n(alpha) > 1) if np.argmax(phi_n(alpha) > 1) > 0 else len(times)
                      for alpha in alpha_arr])
min_p_arr = np.array([np.min(p(alpha_arr[i])[:j_end_arr[i]])
                      for i in range(len(alpha_arr))])
max_sigma_e_arr = 1 - min_p_arr
phi_n_end_arr = np.array([phi_n(alpha_arr[i])[j_end_arr[i] - 1] if j_end_arr[i] == len(times) else 1
                          for i in range(len(alpha_arr))])

# Plotting time-dependent arrays
chosen_alphas = [0.8, 1.05, 1.3]
linestyles = ["dotted", "dashed", "solid"]
fig, axs = plt.subplots(4, 1, sharex=True, figsize=(10, 10))
ax_G, ax_J, ax_phi_n, ax_p = axs[0], axs[1], axs[2], axs[3]
ax_G.plot(times, G, color="darkmagenta", lw=2)
for i, alpha in enumerate(chosen_alphas):
    phi_n_arr = phi_n(alpha)
    j_end = np.argmax(phi_n_arr > 1)
    j_end = len(phi_n_arr) if j_end == 0 else j_end
    ax_J.plot(times[:j_end], J(alpha)[:j_end], label="$\\alpha = " + str(alpha) + "$",
              linestyle=linestyles[i], color="forestgreen", lw=2)
    ax_phi_n.plot(times[:j_end], phi_n_arr[:j_end], label="$\\alpha = " + str(alpha) + "$",
                  linestyle=linestyles[i], color="firebrick", lw=2)
    ax_p.plot(times[:j_end], p(alpha)[:j_end],label="$\\alpha = " + str(alpha) + "$",
              linestyle=linestyles[i], color="hotpink", lw=2)
ax_G.set_ylabel("$G/G_0$")
ax_J.set_ylabel("$J$")
ax_J.legend()
ax_phi_n.set_ylabel("$\\phi_n$")
ax_phi_n.legend()
ax_p.set_ylabel("$p/p_0$")
ax_p.set_xlabel("$t/t_\\mathrm{deg}$")
ax_p.legend()
fig.savefig(f"resources/{middle_path}/plots/time_series.png",
            bbox_inches="tight", dpi=400)

# Plotting in parameter space
fig, axs = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
ax_phi_end, ax_sigma_e_max = axs[0], axs[1]
ax_phi_end.plot(alpha_arr, phi_n_end_arr, color="firebrick", lw=2)
ax_sigma_e_max.plot(alpha_arr, max_sigma_e_arr, color="hotpink", lw=2)
ax_phi_end.set_ylabel("$\\phi_n^{\\mathrm{end}}$")
ax_sigma_e_max.set_ylabel("$|\\sigma_e^{\\mathrm{min}}|/p_0$")
ax_sigma_e_max.set_xlabel("$Qt_\\mathrm{deg}/V_0$")
fig.savefig(f"resources/{middle_path}/plots/param_space.png",
            bbox_inches="tight", dpi=400)
