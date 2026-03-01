import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class TransientThermalSolver2D:
    def __init__(self, Lx, Ly, nx, ny, t0, tf, k, thickness, density, cp):
        self.nx = nx
        self.ny = ny
        self.n_nodes = nx * ny
        self.dx = Lx / (nx - 1)
        self.dy = Ly / (ny - 1)
        self.k = k
        self.t0 = t0
        self.tf = tf
        self.thickness = thickness
        self.density = density
        self.cp = cp

        x = np.linspace(0, Lx, nx)
        y = np.linspace(0, Ly, ny)
        self.X, self.Y = np.meshgrid(x, y)

        self.node_ids = np.arange(self.n_nodes).reshape((nx, ny))

        self.K = np.zeros((self.n_nodes, self.n_nodes))
        self.F = np.zeros(self.n_nodes)
        self.T = np.full(self.n_nodes, 20.0)
        self.C = np.zeros(self.n_nodes)

    def assemble(self):
        kx = (self.k * self.thickness * self.dy) / self.dx
        ky = (self.k * self.thickness * self.dx) / self.dy

        ke = np.array([
            [ (kx+ky)/3,  (kx/6-ky/3), (-kx/3+ky/6), (-kx/6-ky/6)],
            [ (kx/6-ky/3), (kx+ky)/3,  (-kx/6-ky/6), (-kx/3+ky/6)],
            [ (-kx/3+ky/6), (-kx/6-ky/6), (kx+ky)/3,  (kx/6-ky/3)],
            [ (-kx/6-ky/6), (-kx/3+ky/6), (kx/6-ky/3), (kx+ky)/3 ]
        ])

        ce = self.density * self.cp * (self.dx * self.dy * self.thickness)

        for i in range(self.ny - 1):
            for j in range(self.nx - 1):

                nodes = [
                    self.node_ids[i, j],
                    self.node_ids[i, j+1],
                    self.node_ids[i+1, j],
                    self.node_ids[i+1, j+1]
                ]

                self.K[np.ix_(nodes, nodes)] += ke

                for node_id in nodes:
                    self.C[node_id] += ce / 4

    def apply_boundary_conditions(self, top=None, bottom=None, left=None, right=None):

        self.bc_values = {
            'top': top,
            'left': left,
            'right': right,
            'bottom': bottom,
        }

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

        if left is not None:
            self.T[self.node_ids[:, 0]] = left
        if right is not None:
            self.T[self.node_ids[:, -1]] = right
        if top is not None:
            self.T[self.node_ids[-1, :]] = top
        if bottom is not None:
            self.T[self.node_ids[0, :]] = bottom

    def reapply_boundary_values(self):
        if self.bc_values['left'] is not None:
            self.T[self.node_ids[:, 0]] = self.bc_values['left']
            
        if self.bc_values['right'] is not None:
            self.T[self.node_ids[:, -1]] = self.bc_values['right']
            
        if self.bc_values['top'] is not None:
            self.T[self.node_ids[-1, :]] = self.bc_values['top']
            
        if self.bc_values['bottom'] is not None:
            self.T[self.node_ids[0, :]] = self.bc_values['bottom']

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

    def step(self, dt):
        dT = (self.F - self.K @ self.T) / self.C * dt
        self.T += dT

    def solve_transient(self, dt, save_every=10):
        t_current = self.t0
        self.history = []

        while t_current < self.tf:
            self.step(dt)
            self.reapply_boundary_values()

            t_current += dt
            if int(t_current / dt) % save_every == 0:
                self.history.append(self.T.copy().reshape(self.ny, self.nx))

    def get_stable_dt(self):
        alpha = self.k / (self.density * self.cp)
        dt_max = 0.9 * (1 / (2 * alpha * (1/self.dx**2 + 1/self.dy**2)))
        return dt_max
    
    def animate_heat_bloom(self, interval=50):
        fig, ax = plt.subplots(figsize=(8, 6))
        
        cont = ax.contourf(self.X, self.Y, self.history[0], cmap='hot', levels=20)
        fig.colorbar(cont, label='Temperature (°C)')
        ax.set_title("Transient Heat Distribution")

        def update(frame):
            ax.clear()
            new_cont = ax.contourf(self.X, self.Y, self.history[frame], cmap='hot', levels=20)
            ax.set_title(f"Time Step: {frame}")
            return new_cont

        anim = FuncAnimation(fig, update, frames=len(self.history), interval=interval)
        plt.show()
        return anim