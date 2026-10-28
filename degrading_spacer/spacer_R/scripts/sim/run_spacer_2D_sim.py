"""
In this file we run the Simulation class from spacer_R_1D.py
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
import json

from spacer_2D import Simulation

mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams.update({'font.size': 18})
plt.rcParams['text.usetex'] = True

"""
Reading in our parameters
"""
parent = "phys"
trial = "initial_2D"
sub_trial = "alpha_0_X_diff"
middle_path = f"{parent}/{trial}/{sub_trial}"
param_file = open(f"resources/{middle_path}/params.json")
params = json.load(param_file)

# The X or R coordinate we fix for plotting
X_fixed = None
R_fixed = 0.5
# Whether we'll plot on a fixed domain or not
plot_coord = "X" if R_fixed else "R"

# Whether we use Pan and Brassart model or not
p_and_b = False

# The frequency of plotting
# num_lines = N_time / 1
num_lines = 20 if params["comp"]["N_time"] > 20 else params["comp"]["N_time"]

short_quants = ["eta_w", "phi_m", "J", "phi_n", "p", "G", "sigma_RR", "u_x", "u_r"]
num_quants_solving = 7
num_quants_plotting = len(short_quants)
# Whether to save data or not
saving = [True] * num_quants_plotting
saving_2D = [False] * num_quants_plotting
saving_2D[1] = True
# Initialise simulation and figure
sim = Simulation(params, middle_path, plot_coord, num_quants_solving, saving, saving_2D, num_lines)
sim.prepare_figure(short_quants, 3, 3, X_fixed=X_fixed, R_fixed=R_fixed)

sim.solve(p_and_b=p_and_b, X_fixed=X_fixed, R_fixed=R_fixed)
sim.plot_traces(X_fixed, R_fixed)
# sim.plot_responses()
sim.plot_averages()
sim.save_responses_and_averages()
