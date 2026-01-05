"""
In this file we run the TetraPEGHydrogel class from tetra_peg_hydrogel.py
"""

import json

from degrading_spacer.box.scripts import TetraPEGHydrogel

"""
Reading in our parameters
"""
trial = "tetra_peg_hydrogel"
sub_trial = "initial_parameters"
middle_path = f"{trial}/{sub_trial}"
param_file = open(f"resources/{middle_path}/params.json")
params = json.load(param_file)
saving = True

tetra_peg_hydrogel = TetraPEGHydrogel(params, middle_path, saving)
tetra_peg_hydrogel.solve()
tetra_peg_hydrogel.plot()
