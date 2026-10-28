"""
In this file we run the Simulation class from spacer_R_1D.py
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
import numpy as np
import json

from spacer_R_1D import Simulation

mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams.update({'font.size': 18})
plt.rcParams['text.usetex'] = True

"""
Reading in our parameters
"""
parent = "phys"
trial = "initial"
sub_trial = "F_10"
middle_path = f"{parent}/{trial}/{sub_trial}"
param_file = open(f"resources/{middle_path}/params.json")
params = json.load(param_file)

# Whether we'll plot on a fixed domain or not
plot_coord = "R"

# Whether we use Pan and Brassart model or not
p_and_b = False

# The frequency of plotting
# num_lines = N_time / 1
num_lines = 20 if params["comp"]["N_time"] > 20 else params["comp"]["N_time"]

short_quants = ["eta_w", "phi_n", "phi_m"]
num_quants_solving = 7
num_quants_plotting = len(short_quants)
# Whether to save data or not
saving = [True] * num_quants_plotting
# Initialise simulation and figure
sim = Simulation(params, middle_path, plot_coord, num_quants_solving, saving, num_lines)
# print(sim.compute_G(2/3))
sim.prepare_figure(short_quants, 3, 1)

# Read in necessary data if using early-time similarity solution
# ess_dict = {early_quant: pd.read_csv(f"resources/{middle_path}/data/ess_{early_quant}_xi.csv", index_col=0)
#             .to_numpy()[:, 1] for early_quant in ["phi_f", "u_s"]}
# responses_arr = pd.read_csv(f"resources/{middle_path}/data/ess_responses.csv", index_col=0).to_numpy()
# ess_dict["a"], ess_dict["v"] = responses_arr[0, 0], responses_arr[0, 1]
sim.solve(p_and_b=p_and_b)
sim.plot_traces(ftitle="time_traces")
var_scales = {"phi_w_ext": "linear", "lambda_X": "log", "a": "linear", "m": "linear", "p_outer": "log"}
sim.plot_responses(var_scales, ftitle="responses")
sim.plot_averages(ftitle="averages")
sim.save_responses_and_averages()
