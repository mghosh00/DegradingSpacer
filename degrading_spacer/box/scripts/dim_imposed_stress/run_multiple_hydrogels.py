"""
In this file we run the TetraPEGHydrogel class from tetra_peg_hydrogel.py
"""

import json
import matplotlib.pyplot as plt
import numpy as np

from degrading_spacer.box.scripts import TetraPEGHydrogel
from degrading_spacer.box.scripts import solve_hydrogel

"""
Reading in our parameters
"""
trial = "tetra_peg_hydrogel"
sub_trial = "initial_parameters"
middle_path = f"{trial}/{sub_trial}"
param_file = open(f"resources/{middle_path}/params.json")
params = json.load(param_file)
saving = True

mu_eff_tex = "$\\mu_{\\mathrm{eff}}"
sigma_type = "w"
sigma_label_end = "w$"
# alpha_list = [-100, -500, -1000, -5000, -10000, -20000]
alpha_list = [-1000, -5000, -10000, -50000, -100000, -200000]
# alpha_list = [-0.005, -0.01, -0.05, -0.1, -0.5, -1.0]
# alpha_list = np.linspace(-1000, -200000, 1000)
mu_list = [1e-26, 5e-26, 1e-25, 5e-25, 1e-24, 5e-24]
colours = ["firebrick", "hotpink", "darkviolet", "deepskyblue", "turquoise", "forestgreen"]
data_dict_jit = {"t": [], "w": [], "phi_p": [], "zeta": [], "lambda_ex_hat": []}
latex_labels = ["$w$ [m]", "$\\phi_p$", "$\\zeta$", "$\\hat{\\lambda^e_x}$"]
for i, alpha in enumerate(alpha_list):
    print(f"Iteration: {i}")
    params["phys"]["sigma_plus"] = [sigma_type, alpha]
    # params["phys"]["mu_eff"] =  mu_list[i]
    # tetra_peg_hydrogel = TetraPEGHydrogel(params, middle_path, saving)
    # output_dict_nojit = tetra_peg_hydrogel.solve()
    output_dict_jit = solve_hydrogel(params)
    for short_quant in data_dict_jit.keys():
        data_dict_jit[short_quant].append(output_dict_jit[short_quant])
fig, axs = plt.subplots(len(data_dict_jit) - 1, 1, figsize=(6, 8/3 * (len(latex_labels) - 1)), sharex=True)
for i, ax in enumerate(axs):
    times = data_dict_jit["t"][i]
    short_quant = list(data_dict_jit.keys())[i + 1]
    for j, alpha in enumerate(alpha_list):
        data_arr_jit = data_dict_jit[short_quant][j]
        ax.plot(times, data_arr_jit, color=colours[j], label=f"$\\sigma^+ = {alpha}" + sigma_label_end)
        # ax.plot(times, data_arr_jit, color=colours[j], label=f"{mu_eff_tex} = {mu_list[j]}$")
    ax.set_xlabel("$t$ [days]")
    ax.set_ylabel(latex_labels[i])
    if i == len(latex_labels) - 1:
        ax.legend(loc="lower right", prop={'size': 12})
fig.savefig(f"resources/{middle_path}/plots/multiple_hydrogels_.png", bbox_inches="tight",
            dpi=400)
