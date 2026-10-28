"""
In this file we plot responses from simulations.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
import numpy as np
import json
import scipy.special as ss

mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams.update({'font.size': 18})
plt.rcParams['text.usetex'] = True

# Reading in parameters
parent = "phys"
trial = "initial"
sub_trial = "F_10_deg_years_netw_mix_t_end"
middle_path = f"{parent}/{trial}/{sub_trial}"
param_file = open(f"resources/{middle_path}/params.json")
params = json.load(param_file)

# Finding physical values
alpha_hat = params["ibcs"]["F_0"] / (np.pi * params["phys"]["A"] ** 2 * params["ibcs"]["G_0"])
phi_n0 = params["ibcs"]["phi_n0"]
Da_w = params["phys"]["k"] * params["phys"]["h"] * params["phys"]["A"] ** 2 / 86400 / params["phys"]["D_w"]
chi_0, N = params["phys"]["chi_0"], params["phys"]["N"]
delta = (2 * alpha_hat ** (1/3) * Da_w / (phi_n0 * (1 - 2 * chi_0 * (1 - phi_n0)) + (1 - phi_n0) / N)) ** (3/4)
print(delta)
I_star = 1/2 * np.log(np.pi) - 1/2 * ss.sici(np.pi)[1] + np.pi ** 2 / 16 - 1/4 + np.euler_gamma / 2

# Reading in responses file
responses_df = pd.read_csv(f"resources/{middle_path}/data/_responses.csv")

times = responses_df["Time"]
(phi_w_ext_arr, lambda_X_arr, a_arr, m_arr,
 p_arr, I_phi_arr, V_w_arr, I_P_arr, omega_arr,
 b_arr, c_arr) = (responses_df["phi_w_ext"], responses_df["lambda_X"], responses_df["a"], responses_df["m"],
                  responses_df["p"], responses_df["I_phi"], responses_df["V_w"], responses_df["I_P"],
                  responses_df["omega"], responses_df["b"], responses_df["c"])

# How we scale the variables
var_scales = {"phi_w_ext": "linear", "lambda_X": "log",
              "a": "log", "m": "linear", "p_outer": "log", "I_phi": "log", "V_w": "log"}
time_scale = "log" if params["comp"]["log_time"] else "linear"
t_end = np.log(3)
t_label = "$\\epsilon T$"
epsilon_T = t_end - times

# Create figure for the water vol fraction on left, eta_X and left boundary over time
# fig_resp, axs_resp = plt.subplots(nrows=8, ncols=1, figsize=(8, 16), sharex=True)
# ax_phi_w_ext, ax_lambda_X, ax_a, ax_m, ax_p, ax_I_phi, ax_V_w, ax_mixed = axs_resp
fig_resp, axs_resp = plt.subplots(nrows=6, ncols=1, figsize=(8, 12), sharex=True)
ax_lambda_X, ax_a, ax_I_phi, ax_mixed, ax_omega, ax_bc = axs_resp
# ax_phi_w_ext.plot(epsilon_T, phi_w_ext_arr, lw=2, color='deepskyblue')
# ax_phi_w_ext.set_ylabel("$\\phi_{w}^{\\mathrm{ext}}$")
# ax_phi_w_ext.set_xscale(time_scale)
# ax_phi_w_ext.set_yscale(var_scales["phi_w_ext"])
ax_lambda_X.plot(epsilon_T, lambda_X_arr, lw=2, color='darkviolet',
                 label='Numerical')
ax_lambda_X.set_ylabel("$\\lambda_{X}$")
ax_lambda_X.set_xscale(time_scale)
ax_lambda_X.set_yscale(var_scales["lambda_X"])
ax_lambda_X.plot(epsilon_T, 2 * epsilon_T ** (4/3) / alpha_hat ** (1/3),
                 color='darkviolet', linestyle='dashed', label='$T=O(1)$')
ax_lambda_X.plot(epsilon_T, epsilon_T / 2,
                 color='darkviolet', linestyle='dotted', label='$\\tau=O(1)$')
ax_lambda_X.legend()
ax_a.plot(epsilon_T, a_arr, lw=2, color='darkgoldenrod', label='Numerical')
ax_a.plot(epsilon_T, np.sqrt(2) * (alpha_hat / epsilon_T) ** (1/6),
          color='darkgoldenrod', linestyle='dashed', label='$T=O(1)$')
ax_a.plot(epsilon_T, (alpha_hat / (8 * I_star * epsilon_T)) ** (1/2),
          color='darkgoldenrod', linestyle='dotted', label='$\\tau=O(1)$')
ax_a.set_ylabel("$a$")
ax_a.set_xscale(time_scale)
ax_a.set_yscale(var_scales["a"])
ax_a.legend()
# ax_m.plot(epsilon_T, m_arr, lw=2, color='firebrick')
# ax_m.set_ylabel("$m$")
# ax_m.set_yscale(var_scales["m"])
# ax_p.plot(epsilon_T, p_arr, lw=2, color='forestgreen', label='Numerical')
# ax_p.plot(epsilon_T, alpha_hat ** (1/3) * epsilon_T ** (5/3) - 1/2 * epsilon_T ** 2,
#           color='forestgreen', linestyle='dashed', label='Analytic')
# ax_p.plot(epsilon_T, 32 / (2.2 ** 2) * epsilon_T ** 3 / delta - 1/2 * epsilon_T ** 2,
#           color='forestgreen', linestyle='dotted', label='Later')
# ax_p.set_ylabel("$p_{\\mathrm{outer}}$")
# ax_p.set_yscale(var_scales["p_outer"])
# ax_p.legend()
ax_I_phi.plot(epsilon_T, I_phi_arr, lw=2, color='hotpink', label='Numerical')
# ax_I_phi.plot(epsilon_T, epsilon_T * I_phi_arr, lw=2, color='hotpink', label='Multiple', linestyle='dotted')
ax_I_phi.plot(epsilon_T, 3 * delta / 2 / epsilon_T + 1/2/phi_n0,
              color='hotpink', linestyle='dashed', label='Analytic')
ax_I_phi.set_ylabel("$I_{\\mathrm{\\phi}}$")
ax_I_phi.set_yscale(var_scales["I_phi"])
ax_I_phi.legend(loc="upper right")
ax_I_phi.set_xlabel("$\\epsilon T$")
ax_I_phi.set_xscale("log")
# ax_V_w.plot(epsilon_T, V_w_arr - 0.02635, lw=2, color='darkorange', label='Numerical')
# ax_V_w.plot(epsilon_T, 5 * phi_n0 * epsilon_T, color='darkorange', linestyle='dashed', label='Analytic')
# ax_V_w.set_ylabel("$V_w$")
# ax_V_w.set_yscale(var_scales["V_w"])
# ax_V_w.legend()
V = lambda_X_arr * a_arr ** 2 / 2
dV_dt = - np.gradient(V, epsilon_T)
# print(V, dV_dt)
# ax_mixed.plot(epsilon_T, lambda_X_arr ** 2, lw=2, color='darkviolet', label='term 1')
RHS_1 = - dV_dt
b_arr = (1 - (1 - epsilon_T) ** 4) / lambda_X_arr / a_arr
RHS_2 = lambda_X_arr ** 2 * a_arr ** 2 / (4 * epsilon_T * Da_w) * (phi_n0 * (1 - 2 * chi_0 * (1 - phi_n0)) + (1 - phi_n0) / N)
ax_mixed.plot(epsilon_T, RHS_1, lw=2, color='forestgreen', label='LHS')
ax_mixed.plot(epsilon_T, RHS_2, lw=2, color='darkorange', label='RHS')

ax_mixed.set_ylim(1e-1, 1e1)
ax_mixed.set_yscale("log")
ax_mixed.legend()
# ax_mixed.set_xlabel("$\\epsilon T$")
ax_mixed.set_xscale("log")
# ax_mixed.set_xlim(1e-4, 1e-2)

ax_omega.plot(epsilon_T, omega_arr, lw=2, color='deepskyblue', label='Numerical')
# ax_omega.set_xlabel("$\\epsilon T$")
ax_omega.set_ylabel("$\\omega$")
# ax_omega.set_yscale("log")
ax_omega.set_xscale("log")
ax_omega.legend()

ax_bc.plot(epsilon_T, b_arr, lw=2, color='firebrick', label='b Numerical')
ax_bc.plot(epsilon_T, 16 * (2 * I_star * epsilon_T / alpha_hat) ** (1/2), linestyle='dashed',
           color='firebrick', label='b Analytical')
ax_bc.plot(epsilon_T, -c_arr, lw=2, color='forestgreen', label='c Numerical')
ax_bc.set_xlabel("$\\epsilon T$")
ax_bc.set_ylabel("$b,c$")
ax_bc.set_yscale("log")
ax_bc.set_xscale("log")
ax_bc.set_ylim(1e-2, 1e1)
# ax_bc.legend()

fig_resp.savefig(f"resources/{middle_path}/plots/detailed_responses.png", bbox_inches="tight")

