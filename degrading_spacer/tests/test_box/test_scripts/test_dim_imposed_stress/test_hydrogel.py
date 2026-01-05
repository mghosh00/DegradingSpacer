import copy
import json
import pandas as pd
import numpy as np

import unittest
from unittest import TestCase
from unittest import mock

from degrading_spacer.box.scripts import Hydrogel


class TestHydrogel(TestCase):
    """Tests the `Hydrogel` class.
    """

    def setUp(self):
        trial = "tetra_peg_hydrogel"
        sub_trial = "initial_parameters"
        middle_path = f"{trial}/{sub_trial}"
        param_file = open(f"../../resources/{middle_path}/test_params.json")
        param_file_alpha = open(f"../../resources/{middle_path}/test_params_alpha.json")
        params = json.load(param_file)
        params_alpha = json.load(param_file_alpha)
        param_file.close()
        param_file_alpha.close()
        saving = False
        self.hydrogel = Hydrogel(params, middle_path, saving)
        self.hydrogel_alpha = Hydrogel(params_alpha, middle_path, saving)
        params_bad = copy.deepcopy(params)
        params_bad["phys"]["const_law"] = "Hencky"
        self.hydrogel_bad = Hydrogel(params_bad, middle_path, saving)

    def test_construct(self):
        self.assertEqual(1.0, self.hydrogel.delta_t)
        self.assertEqual(10, self.hydrogel.N_time)
        self.assertEqual(2, self.hydrogel.sigma_plus)
        self.assertEqual(0.5, self.hydrogel_alpha.alpha)
        self.assertEqual(1.38e-23, self.hydrogel.k_B)
        self.assertEqual(300, self.hydrogel.T)
        self.assertListEqual([3, 4], [self.hydrogel.chi_1, self.hydrogel.chi_2])
        self.assertEqual(3e-29, self.hydrogel.v)
        self.assertEqual(5, self.hydrogel.k)
        self.assertEqual(6, self.hydrogel.h)
        self.assertEqual(0.5, self.hydrogel.r_deg)
        self.assertEqual("NH", self.hydrogel.const_law)
        self.assertListEqual([7, 8, 9], [self.hydrogel.w_0, self.hydrogel.d_0, self.hydrogel.h_0])
        self.assertEqual(0.6, self.hydrogel.rho_0)
        self.assertEqual(0.0, self.hydrogel.zeta_0)
        self.assertEqual(10, self.hydrogel.G_0)
        pd.testing.assert_frame_equal(pd.DataFrame(), self.hydrogel.soln_df)
        self.assertEqual("resources/tetra_peg_hydrogel/initial_parameters/plots", self.hydrogel.plot_path)
        self.assertEqual("resources/tetra_peg_hydrogel/initial_parameters/data", self.hydrogel.data_path)
        self.assertFalse(self.hydrogel.saving)
        self.assertListEqual([11, 12], self.hydrogel.figsize)
        self.assertEqual(2, self.hydrogel.nrows)
        self.assertEqual("test t label", self.hydrogel.xlabel)
        self.assertListEqual(["zeta", "G"], self.hydrogel.outputs)
        self.assertListEqual(["darkviolet", "darkgoldenrod"], self.hydrogel.colours)
        self.assertListEqual(["$\\zeta$", "$G$"], self.hydrogel.ylabels)
        self.assertEqual(2, self.hydrogel.num_plots)

    def test_G(self):
        with self.assertRaises(NotImplementedError) as nie:
            self.hydrogel.G(0.0)
        self.assertEqual(str(nie.exception),
                         "The shear modulus method cannot be called directly from the Hydrogel class.")

    def test_dG_dzeta(self):
        with self.assertRaises(NotImplementedError) as nie:
            self.hydrogel.dG_dzeta(0.0)
        self.assertEqual(str(nie.exception),
                         "The shear modulus derivative method cannot be called directly from the Hydrogel class.")

    def test_f(self):
        with self.assertRaises(NotImplementedError) as nie:
            self.hydrogel.f(0.0)
        self.assertEqual(str(nie.exception),
                         "The mass loss ratio method cannot be called directly from the Hydrogel class.")

    def test_df_dzeta(self):
        with self.assertRaises(NotImplementedError) as nie:
            self.hydrogel.df_dzeta(0.0)
        self.assertEqual(str(nie.exception),
                         "The mass loss ratio derivative method cannot be called directly from the Hydrogel class.")

    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.G')
    def test_Pi(self, mock_G):
        mock_G.return_value = 9.0
        expected_Pi = 5.0606
        self.assertAlmostEqual(expected_Pi, self.hydrogel.Pi(0.5, 1.5, 0.6), 4)
        with self.assertRaises(ValueError) as ve:
            self.hydrogel_bad.Pi(0.0, 1.0, 0.5)
        self.assertEqual(str(ve.exception),
                         "Constitutive law 'Hencky' not implemented.")

    def test_omega_c(self):
        self.assertEqual(self.hydrogel.omega_c(0.5), 15)

    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.df_dzeta')
    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.G')
    def test_omega_f(self, mock_G, mock_df_dzeta):
        mock_G.return_value = 9.0
        mock_df_dzeta.return_value = 8.0
        omega_f_expected = 4.6810
        self.assertAlmostEqual(omega_f_expected, self.hydrogel.omega_f(0.5, 1.5, 0.6) * 1e-9,
                               4)
        with self.assertRaises(ValueError) as ve:
            self.hydrogel_bad.omega_f(0.0, 1.0, 0.5)
        self.assertEqual(str(ve.exception),
                         "Constitutive law 'Hencky' not implemented.")

    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.df_dzeta')
    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.f')
    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.dG_dzeta')
    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.G')
    def test_omega_g(self, mock_G, mock_dG_dzeta, mock_f, mock_df_dzeta):
        mock_G.return_value = 9.0
        mock_dG_dzeta.return_value = -2.0
        mock_f.return_value = 0.5
        mock_df_dzeta.return_value = 8.0
        omega_g_expected = 260.43056
        self.assertAlmostEqual(omega_g_expected, self.hydrogel.omega_g(0.5, 1.5, 0.6), 4)
        with self.assertRaises(ValueError) as ve:
            self.hydrogel_bad.omega_g(0.0, 1.0, 0.5)
        self.assertEqual(str(ve.exception),
                         "Constitutive law 'Hencky' not implemented.")

    def test_func_lambda_phi(self):
        u = np.array([1.5, 0.5])
        args = (self.hydrogel.sigma_plus, 9.0, self.hydrogel.k_B * self.hydrogel.T, self.hydrogel.chi_1,
                self.hydrogel.chi_2, self.hydrogel.v)
        expected_1 = 1.0345
        expected_2 = 8.5384
        actual_1, actual_2 = tuple(self.hydrogel.func_lambda_phi(u, args[0], args[1], args[2],
                                                                 args[3], args[4], args[5]))
        self.assertAlmostEqual(expected_1, actual_1, 4)
        self.assertAlmostEqual(expected_2, actual_2 / (10 ** 6), 4)

    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.G')
    def test_calculate_lambda_phi(self, mock_G):
        mock_G.return_value = 9.0
        lambda_ex_1, phi_1 = self.hydrogel.calculate_lambda_phi(0.5, 1.5, 0.5)
        mock_G.return_value = 6.0
        lambda_ex_2, phi_2 = self.hydrogel.calculate_lambda_phi(0.5, 5.0, 0.2)
        mock_G.return_value = 1.0
        lambda_ex_3, phi_3 = self.hydrogel.calculate_lambda_phi(0.5, 0.3, 0.9)
        eqn_1a = phi_1 ** (1/3) * (lambda_ex_1 ** 2 - 1 / lambda_ex_1) - 2/9
        eqn_2a = phi_2 ** (1/3) * (lambda_ex_2 ** 2 - 1 / lambda_ex_2) - 2/6
        eqn_3a = 1 * phi_3 ** (1/3) * (lambda_ex_3 ** 2 - 1 / lambda_ex_3) - 2
        eqn_1b = 1.38e8 * (np.log(1 - phi_1) + phi_1 - phi_1 ** 2 + 8 * phi_1 ** 3) + 9 * phi_1 ** (1 / 3) / lambda_ex_1
        eqn_2b = 1.38e8 * (np.log(1 - phi_2) + phi_2 - phi_2 ** 2 + 8 * phi_2 ** 3) + 6 * phi_2 ** (1 / 3) / lambda_ex_2
        eqn_3b = 1.38e8 * (np.log(1 - phi_3) + phi_3 - phi_3 ** 2 + 8 * phi_3 ** 3) + 1 * phi_3 ** (1 / 3) / lambda_ex_3
        self.assertAlmostEqual(eqn_1a, 0, 4)
        self.assertAlmostEqual(eqn_2a, 0, 3)
        self.assertAlmostEqual(eqn_3a, 0, 2)
        self.assertAlmostEqual(eqn_1b, 0, 1)
        self.assertAlmostEqual(eqn_2b, 0, 2)
        self.assertAlmostEqual(eqn_3b, 0, 2)

    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.omega_g')
    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.omega_f')
    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.omega_c')
    def test_calculate_zeta(self, mock_omega_c, mock_omega_f, mock_omega_g):
        mock_omega_c.return_value = 0.5
        mock_omega_f.return_value = -0.1
        mock_omega_g.return_value = -0.2
        zeta_expected = 0.7
        zeta_actual = self.hydrogel.calculate_zeta(0.5, 1.5, 0.6)
        self.assertEqual(zeta_expected, zeta_actual)

    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.G')
    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.postprocessing')
    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.calculate_zeta')
    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.calculate_lambda_phi')
    @mock.patch('builtins.print')
    def test_solve(self, mock_print, mock_calculate_lambda_phi, mock_calculate_zeta, mock_postprocessing, mock_G):
        mock_calculate_lambda_phi.side_effect = [(1.0, 1.0), (1.1, 0.9), (1.2, 0.8), (1.3, 0.7), (1.4, 0.6), (1.5, 0.5),
                                                 (1.6, 0.4), (1.7, 0.3), (1.8, 0.2), (1.9, 0.1), (2.0, 0.05)]
        zeta_side_effect = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]
        mock_calculate_zeta.side_effect = zeta_side_effect
        mock_G.side_effect = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, -0.1]
        soln_df = self.hydrogel.solve()
        t_strings = ["0.00", "1.00", "2.00", "3.00", "4.00", "5.00", "6.00", "7.00", "8.00", "9.00"]
        for i, call in enumerate(mock_print.call_args_list):
            args, _ = call
            t_str = t_strings[i]
            self.assertTrue(f"Time: {t_str}" in args)
        mock_postprocessing.assert_called_once()
        actual_zeta = soln_df["zeta"].to_numpy()
        np.testing.assert_array_equal(np.array([0.0] + zeta_side_effect[:-3]), actual_zeta)
        actual_lambda = soln_df["lambda_ex"].to_numpy()
        np.testing.assert_array_equal(np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]),
                                      actual_lambda)
        actual_phi = soln_df["phi"].to_numpy()
        np.testing.assert_array_equal(np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]),
                                      actual_phi)

    def test_add_soln(self):
        self.hydrogel.add_soln("test", np.array(range(11)))
        soln_df = self.hydrogel.soln_df
        np.testing.assert_array_equal(np.array(range(11)),
                                      soln_df["test"].to_numpy())

    @mock.patch('pandas.DataFrame.to_csv')
    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.f')
    @mock.patch('degrading_spacer.box.scripts.dim_imposed_stress.hydrogel.Hydrogel.G')
    def test_postprocessing(self, mock_G, mock_f, mock_to_csv):
        mock_G.return_value = np.linspace(10, 5, 11)
        mock_f.return_value = np.linspace(0, 0.5, 11)
        self.hydrogel.add_soln("zeta", np.linspace(0, 0.5, 11))
        self.hydrogel.add_soln("lambda_ex", np.linspace(1, 2, 11))
        phi = np.linspace(1, 0.1, 11)
        self.hydrogel.add_soln("phi", phi)
        self.hydrogel.postprocessing()
        df = self.hydrogel.soln_df
        np.testing.assert_array_equal(np.linspace(10, 5, 11),
                                      df["G"].to_numpy())
        np.testing.assert_array_equal(phi ** (1/3) * np.linspace(10, 5, 11),
                                      df["G_s"].to_numpy())
        np.testing.assert_array_equal(np.linspace(0, 0.5, 11),
                                      df["f"].to_numpy())
        self.assertAlmostEqual(1.5, df["C"].to_numpy()[-1] * 1e-29, 4)
        np.testing.assert_array_equal(1 / phi,
                                      df["Q"].to_numpy())
        self.assertAlmostEqual(5, df["J"].to_numpy()[-1], 4)
        self.assertAlmostEqual(23.9397, df["w"].to_numpy()[-1], 4)
        self.assertAlmostEqual(9.6731, df["d"].to_numpy()[-1], 4)
        self.assertAlmostEqual(10.8822, df["h"].to_numpy()[-1], 4)
        self.assertAlmostEqual(8.1228, df["sigma"].to_numpy()[-1], 4)
        self.assertEqual(0, mock_to_csv.call_count)
        self.hydrogel.saving = True
        self.hydrogel.postprocessing()
        mock_to_csv.assert_called_once_with("resources/tetra_peg_hydrogel/initial_parameters/data/hydrogel_outputs.csv")


if __name__ == '__main__':
    unittest.main()