"""
In this file we run a steady state system of ODEs in R
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
import json
import scipy.integrate as si

mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams.update({'font.size': 18})
plt.rcParams['text.usetex'] = True

"""
Reading in our parameters
"""
parent = "phys"
trial = "initial"
sub_trial = "F_10_netw_mix_long_deg"
middle_path = f"{parent}/{trial}/{sub_trial}"
param_file = open(f"resources/{middle_path}/params.json")
params = json.load(param_file)

lambda_X = 0.5
f_vol = 0.05

phi_n0 = params["ibcs"]["phi_n0"]
chi_0 = params["phys"]["chi_0"]
N = params["phys"]["N"]
v_hat = params["phys"]["v_w"] / params["phys"]["v_m"]


def fun(x, y):
    R = x
    u_r, phi_w, phi_m = y[0], y[1], y[2]
    phi_n0, f_vol, lambda_X = params["ibcs"]["phi_n0"], 0.05, 0.5
    chi_0, N, v_hat = params["phys"]["chi_0"], params["phys"]["N"],  params["phys"]["v_w"] / params["phys"]["v_m"]
    A_w, A_m = 0.01, 0.001
    u_r_rhs = (phi_n0 - f_vol) / lambda_X * R / (u_r + R) / (1 - phi_m - phi_w) - 1
    a = (1 - phi_w) - 2 * chi_0 * phi_w * (1 - phi_w) + phi_w / N
    b = phi_w / N - v_hat * phi_w
    c = phi_m / N / v_hat - phi_m / v_hat - chi_0 / v_hat * phi_m * (1 - 2 * phi_w)
    d = (1 - phi_m) + phi_m / N / v_hat
    det_M = a * d - b * c
    pre_factor = (phi_n0 - f_vol) * R / (lambda_X ** 2 * (u_r + R) ** 2 * (1 - phi_m - phi_w) * det_M)
    phi_w_rhs = pre_factor * (d * A_w - b * A_m)
    phi_m_rhs = pre_factor * (-c * A_w + a * A_m)
    return np.vstack([u_r_rhs, phi_w_rhs, phi_m_rhs])


def fun_2(x, y):
    R = x
    u_r, phi_w, phi_m = y[0], y[1], y[2]
    return np.vstack([u_r * R, phi_w, phi_m])


def bc(ya, yb):
    return np.array([ya[0], yb[1] - 1 + phi_n0, yb[2]])


R = np.linspace(0, 1, 100)
y = np.vstack([0.01 * np.ones((1, 100)), 1.1 * (1 - phi_n0) * np.ones((1, 100)), 0.01 * np.zeros((1, 100))])

res = si.solve_bvp(fun, bc, R, y)
u_r, phi_w, phi_m = res.sol(R)[0], res.sol(R)[1], res.sol(R)[2]

fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
ax_u_r, ax_phi_w, ax_phi_m, ax_r = axs[0], axs[1], axs[2], axs[3]
ax_u_r.plot(R, u_r, color="darkviolet")
ax_u_r.set_ylabel("$u_r$")
ax_phi_w.plot(R, phi_w, color="forestgreen")
ax_phi_w.set_ylabel("$\\phi_w$")
ax_phi_m.plot(R, phi_m, color="darkgoldenrod")
ax_phi_m.set_ylabel("$\\phi_m$")
ax_r.plot(R, u_r + R, color="firebrick")
ax_r.set_ylabel("$r$")
ax_r.set_xlabel("$R$")
fig.savefig(f"resources/{middle_path}/plots/ss.png", bbox_inches="tight")
