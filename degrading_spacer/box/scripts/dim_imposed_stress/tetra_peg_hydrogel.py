"""This class inherits fromm Hydrogel and incorporates the specific laws for
the shear modulus and mass loss ratio for a tetra-PEG hydrogel. This hydrogel
is cross-linked, made up of three different types of tetra-PEG precursors and
has cleavable ester linkages. See https://doi.org/10.1016/j.jmps.2022.105016 for
more information (Pan and Brassart, 2022).
"""

from .hydrogel import Hydrogel


class TetraPEGHydrogel(Hydrogel):
    """A class to represent a degrading tetra-PEG hydrogel with specific laws
    for the shear modulus, G, and the mass loss ratio, f.
    """

    def __init__(self, _params: dict, _middle_path: str, _saving: bool):
        """Initialiser method.

        :param _params: The parameter dictionary.
        :param _middle_path: The middle path used for plotting.
        :param _saving: Whether we save data or not.
        """
        super().__init__(_params, _middle_path, _saving)

    @staticmethod
    def xi(_beta: float):
        """Finds the cycle rank in terms of beta.

        :param _beta: The average connectivity of the network.
        :return: The cycle rank, xi.
        """
        return (1/2 + (1/_beta - 3/4) ** (1/2)) * (3/2 - (1/_beta - 3/4) ** (1/2)) ** 3

    @staticmethod
    def P_infinity(_beta: float):
        """Finds the density of elastically effective chains.

        :param _beta: The average connectivity of the network.
        :return: The density of elastically effective chains, P_infinity.
        """
        return - 1/2 + (1/_beta - 3/4) ** (1/2)

    def G(self, _zeta: float):
        """Returns the shear modulus for a specific tetra-PEG hydrogel. Overrides
        the parent class method.

        :param _zeta: The current degradation state.
        :return: The shear modulus.
        """
        beta = self.beta(_zeta)
        xi = self.xi(beta)
        xi_0 = self.xi(self.beta_0)
        return self.G_0 * xi / xi_0

    def dG_dzeta(self, _zeta: float):
        """Returns the derivative of the shear modulus for a specific tetra-PEG
        hydrogel. Overrides the parent class method.

        :param _zeta: The current degradation state.
        :return: The derivative of the shear modulus.
        """
        beta = self.beta(_zeta)
        xi_0 = self.xi(self.beta_0)
        factor1 = - 2 * self.G_0 * self.beta_0 * self.r_deg / xi_0 / beta ** 2
        factor2 = (3/2 - (1/beta - 3/4) ** (1/2)) ** 2
        return factor1 * factor2

    def f(self, _zeta: float):
        """Returns the mass loss ratio for a specific tetra-PEG hydrogel. Overrides
        the parent class method.

        :param _zeta: The current degradation state.
        :return: The mass loss ratio.
        """
        beta = self.beta(_zeta)
        P_infinity = self.P_infinity(beta)
        P_infinity_0 = self.P_infinity(self.beta_0)
        return (P_infinity ** 4 - P_infinity_0 ** 4) / (1 - P_infinity_0 ** 4)

    def df_dzeta(self, _zeta: float):
        """Returns the derivative of the mass loss ratio for a specific tetra-PEG
        hydrogel. Overrides the parent class method.

        :param _zeta: The current degradation state.
        :return: The derivative of the mass loss ratio.
        """
        beta = self.beta(_zeta)
        P_infinity = self.P_infinity(beta)
        P_infinity_0 = self.P_infinity(self.beta_0)
        factor1 = 2 * self.beta_0 * self.r_deg * P_infinity ** 3
        factor2 = (1/beta - 3/4) ** (-1/2)
        denominator = beta ** 2 * (1 - P_infinity_0 ** 4)
        return factor1 * factor2 / denominator
