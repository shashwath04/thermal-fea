import numpy as np
import matplotlib.pyplot as plt

class ThermalSolver2D:
    def __init__(self, Lx, Ly, nx, ny, k, thickness):
        self.nx = nx
        self.ny = ny
        self.n_nodes = nx * ny
        self.dx = Lx / (nx - 1)
        self.dy = Lx / (ny - 1)
        self.k = k
        self.thickness = thickness

        x = np.linspace(0, Lx, nx)
        y = np.linspace(0, Ly, ny)
        self.X, self.Y = np.meshgrid(x, y)

        self.node_ids = np.arange(self.n_nodes).reshape((nx, ny))

        self.K = np.zeros((self.n_nodes, self.n_nodes))
        self.F = np.zeros(self.n_nodes)
        self.T = None


    def assemble(self):
        kx = (self.k * self.thickness * self.dy) / self.dx
        ky = (self.k * self.thickness * self.dx) / self.dy

        ke = np.array([
            [ (kx+ky)/3,  (kx/6-ky/3), (-kx/3+ky/6), (-kx/6-ky/6)],
            [ (kx/6-ky/3), (kx+ky)/3,  (-kx/6-ky/6), (-kx/3+ky/6)],
            [ (-kx/3+ky/6), (-kx/6-ky/6), (kx+ky)/3,  (kx/6-ky/3)],
            [ (-kx/6-ky/6), (-kx/3+ky/6), (kx/6-ky/3), (kx+ky)/3 ]
        ])

        for i in range(self.ny - 1):
            for j in range(self.nx - 1):

                nodes = [
                    self.node_ids[i, j],
                    self.node_ids[i, j+1],
                    self.node_ids[i+1, j],
                    self.node_ids[i+1, j+1]
                ]

                self.K[np.ix_(nodes, nodes)] += ke

    def apply_boundary_conditions(self, top=None, bottom=None, left=None, right=None):

        if left is not None:
            edge_nodes = self.node_ids[:, 0]
            for node_id in edge_nodes:
                self.K[node_id, :] = 0
                self.K[node_id, node_id] = 1
                self.F[node_id] = left

        if right is not None:
            edge_nodes = self.node_ids[:, -1]
            for node_id in edge_nodes:
                self.K[node_id, :] = 0
                self.K[node_id, node_id] = 1
                self.F[node_id] = right

        if top is not None:
            edge_nodes = self.node_ids[-1, :]
            for node_id in edge_nodes:
                self.K[node_id, :] = 0
                self.K[node_id, node_id] = 1
                self.F[node_id] = top

        if bottom is not None:
            edge_nodes = self.node_ids[0, :]
            for node_id in edge_nodes:
                self.K[node_id, :] = 0
                self.K[node_id, node_id] = 1
                self.F[node_id] = bottom

    def add_heat_source(self, x_range, y_range, q_dot):
        for i in range(self.ny - 1):
            for j in range(self.nx - 1):
                mid_x = (self.X[i, j] + self.X[i, j+1]) / 2
                mid_y = (self.Y[i, j] + self.Y[i+1, j]) / 2
                
                if (x_range[0] <= mid_x <= x_range[1] and 
                    y_range[0] <= mid_y <= y_range[1]):
                    
                    Q_el = q_dot * (self.dx * self.dy * self.thickness)
                    nodes = [self.node_ids[i,j], self.node_ids[i,j+1], 
                            self.node_ids[i+1,j], self.node_ids[i+1,j+1]]
                    
                    for node_id in nodes:
                        self.F[node_id] += Q_el / 4


    def solve(self, plotter=False):
        T_vec = np.linalg.solve(self.K, self.F)
        self.T = T_vec.reshape((self.ny, self.nx))

        if plotter:
            plt.contourf(self.X, self.Y, self.T, 20, cmap='YlOrRd')

        return self.T