import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams.update({'font.size': 18})
plt.rcParams['text.usetex'] = True

import os
import json


"""
Reading in our parameters
"""
parent = "phys"
trial = "initial_2D"
sub_trial = "alpha_0_X_diff"
middle_path = f"{parent}/{trial}/{sub_trial}"
data_path = f"resources/{middle_path}/data"
plot_path = f"resources/{middle_path}/plots"
param_file = open(f"resources/{middle_path}/params.json")
params = json.load(param_file)
saving = True
short_quant = "phi_m"
short_quant_tex = "$\\phi_m$"
colourmap = "viridis"

q_df = pd.read_csv(f"{data_path}/_{short_quant}_XR.csv", index_col=0)
q_arr = q_df.to_numpy()[:, 2:]
norm = mpl.colors.Normalize(np.min(q_arr), np.max(q_arr))

X, R = q_df['X'].to_numpy(), q_df['R'].to_numpy()
set_X, set_R = set(X.tolist()), set(R.tolist())
N_X, N_R = len(set_X), len(set_R)
X_arr, R_arr = np.array(X[::N_R]), np.array(R[:N_R])
X_mesh, R_mesh = np.meshgrid(X_arr, R_arr)
assert N_X * N_R == len(X)
columns = q_df.columns
q_t_arrs = {}
for t_str in columns[2:]:
    t = float(t_str)
    q_t = q_df[t_str]
    q_t_arr = np.array([[q_t[i * N_R + j] for i in range(N_X)] for j in range(N_R)])
    q_t_arrs[t] = q_t_arr

# We store each frame separately before making the .gif file
if not os.path.exists(f"{plot_path}/frames"):
    os.makedirs(f"{plot_path}/frames")

images = []
num_frames = min(len(q_t_arrs), 50)
frame_ratio = (len(q_t_arrs) - 1) / (num_frames - 1)
for n in range(num_frames):
    m = int(np.floor(n * frame_ratio)) if n != (num_frames - 1) else -1
    t = list(q_t_arrs.keys())[m]
    q_t_arr = q_t_arrs[t]
    str_t = np.format_float_positional(float(t), precision=3, unique=False,
                                       fractional=False, trim='k')
    """
    Set up figure for the overall plot
    """
    print("Time:", str_t)
    figsize = (10, 8)
    fig = plt.figure(constrained_layout=True, figsize=figsize)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.05])
    ax = fig.add_subplot(gs[0, 0])

    cmap = mpl.colormaps[colourmap].copy()
    cmap.set_bad(alpha=0)

    pc = ax.pcolormesh(X_mesh, R_mesh, q_t_arr, cmap=cmap, norm=norm)
    ax.set_xlabel("$X$")
    ax.set_ylabel("$R$")
    ax.set_xlim(X_arr[0], X_arr[-1])
    ax.set_ylim(R_arr[0], R_arr[-1])
    ax.set_title(f"$t = {str_t}$")
    cax = fig.add_subplot(gs[0, 1])
    cbar = fig.colorbar(pc, cax=cax)
    cbar.ax.set_ylabel(short_quant_tex)
    # Save figure
    frame_path = f"{plot_path}/frames/frame_{n}.png"
    fig.savefig(frame_path)
    image = Image.open(frame_path)
    images.append(image)
    os.remove(frame_path)
    plt.close()

# Make the .gif and delete the frames directory
images[0].save(f"{plot_path}/cylinder_{short_quant}.gif", save_all=True,
               append_images=images[1:], duration=20000/num_frames, loop=0)
os.rmdir(f"{plot_path}/frames")
