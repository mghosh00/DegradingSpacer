import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from PIL import Image

mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams.update({'font.size': 18})
plt.rcParams['text.usetex'] = True

import os
import json

from degrading_spacer.box.scripts import TetraPEGHydrogel

"""
Reading in our parameters
"""
trial = "tetra_peg_hydrogel"
sub_trial = "initial_parameters"
middle_path = f"{trial}/{sub_trial}"
plot_path = f"resources/{middle_path}/plots"
param_file = open(f"resources/{middle_path}/params.json")
params = json.load(param_file)
saving = True

tetra_peg_hydrogel = TetraPEGHydrogel(params, middle_path, saving)
data_df = tetra_peg_hydrogel.solve()
times = data_df["t"].to_numpy()
w_arr = data_df["w"].to_numpy()
h_arr = data_df["h"].to_numpy()
d_arr = data_df["d"].to_numpy()

# We store each frame separately before making the .gif file
if not os.path.exists(f"{plot_path}/frames"):
    os.makedirs(f"{plot_path}/frames")

images = []
num_frames = 50
frame_ratio = (len(times) - 1) / (num_frames - 1)
for n in range(num_frames):
    m = int(np.floor(n * frame_ratio)) if n != (num_frames - 1) else -1
    t, w, h, d = times[m], w_arr[m], h_arr[m], d_arr[m]
    str_t = np.format_float_positional(float(t), precision=3, unique=False,
                                       fractional=False, trim='k')
    """
    Set up figure for the overall plot
    """
    # Create axis
    x, y, z = np.indices((37, 37, 37))
    w_mm, d_mm, h_mm = int(1000 * w), int(1000 * d), int(1000 * h)
    cuboid = (x < w_mm) & (y < d_mm) & (z < h_mm)
    # Create Data
    # data = np.ones(axes, dtype=np.bool_)
    # Control Transparency
    alpha = 0.9
    # Control colour
    colours = np.empty(list(cuboid.shape) + [4], dtype=np.float32)
    colours[cuboid] = [0, 0, 1, alpha] # blue
    # print(colours)
    # Plot figure
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')
    print("Time:", str_t)
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$y$ [mm]")
    ax.set_zlabel("$z$ [mm]")
    ax.axes.set_xlim3d(left=0, right=37)
    ax.axes.set_ylim3d(bottom=0, top=37)
    ax.axes.set_zlim3d(bottom=0, top=37)
    ax.set_title(f"$t = {str_t}$ days")

    # Voxels is used to customizations of the
    # sizes, positions and colors.
    ax.voxels(cuboid, facecolors=colours)
    ax.set_box_aspect((1, 1, 1))
    # Save figure
    frame_path = f"{plot_path}/frames/frame_{n}.png"
    fig.savefig(frame_path)
    image = Image.open(frame_path)
    images.append(image)
    os.remove(frame_path)
    plt.close()

# Make the .gif and delete the frames directory
images[0].save(f"{plot_path}/cuboid.gif", save_all=True,
               append_images=images[1:], duration=20000/num_frames, loop=0)
os.rmdir(f"{plot_path}/frames")
