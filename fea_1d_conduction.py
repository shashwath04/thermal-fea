import numpy as np
import matplotlib.pyplot as plt

class OneDConductionFEA:
    def __init__(self, L_tot, k, d, n):
        self.n = n
        self.L_tot = L_tot
        self.k = k
        self.d = d

        self.Ac = np.pi * d ** 4 / 2
        self.dx = L_tot / n

        self.nodes = np.linspace(0, L_tot, n)

        self.K = np.zeros((n, n))
        self.F = np.zeros(n)
        self.T = None

    def add_heat_gen(self, x_start, x_end, q_dot):

        for i in (range(self.n - 1)):
            midpoint = (self.nodes[i] + self.nodes[i+1]) / 2

            if x_start <= midpoint <= x_end:
                Q_elemental = q_dot * self.Ac * self.dx
                self.F[i] += Q_elemental / 2
                self.F[i+1] += Q_elemental / 2

    def assemble(self):
        ke = (self.k * self.Ac / self.dx) * np.array([[1, -1], [-1, 1]])
        
        for i in range(self.n - 1):
            self.K[i:i+2, i:i+2] += ke

    def apply_boundary_conditions(self, T_left, T_right):
        self.K[0] = 0
        self.K[0, 0] = 1
        self.F[0] = T_left

        self.K[-1] = 0
        self.K[-1, -1] = 1
        self.F[-1] = T_right

    def solve(self, plotter=False):

        self.T = np.linalg.solve(self.K, self.F)

        if plotter == True:
            plt.plot(self.T)
            plt.xlabel("Node")
            plt.ylabel("Temperature")

        return self.T