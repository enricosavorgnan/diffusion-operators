"""Finite-Element Method and Spectral Analysis Pipelines"""
from pathlib import Path
import numpy as np
import scipy as sp
import time

class FEM_1D:
    def __init__(self,
                 params : dict,
                 *args, **kwargs):
        self.params = params

        self.x0_min, self.x0_max = self.params["domain"]
        self.L = self.x0_max - self.x0_min
        self.number_points = self.params["number_points"]
        self.number_chunks = self.number_points-1
        self.number_interior = self.number_points-2
        self.x_step = self.L / self.number_chunks

        self.x = np.linspace(self.x0_min, self.x0_max, self.number_points)[1:-1]    # Exclude boundary points

        # Precomputed 2-point Gauss-Legendre Quadrature points and weigths
        self._gp_s = np.array([0.5 * (1.0 - 1.0/np.sqrt(3.0)), 0.5 * (1.0 + 1.0/np.sqrt(3.0))])
        self._gp_w = np.array([0.5, 0.5])


    def _eval_C(self, u: np.ndarray):
        """ Exact P1 Galerkin convection vector using 2-point Gauss-Legendre Quadrature method """
        # Domains
        u_domain = np.zeros(self.number_points)
        u_domain[1:-1] = u
        u_left = u_domain[:-1]
        u_right = u_domain[1:]
        du = u_right - u_left

        C_domain = np.zeros(self.number_points)

        # Quadrature method
        for s, w in zip(self._gp_s, self._gp_w):
            phi_left = 1.0 - s
            phi_right = s
            u_q = u_left * phi_left + u_right * phi_right
            integrand = w * u_q * du
            C_domain[:-1] += integrand * phi_left
            C_domain[1:] += integrand * phi_right

        return C_domain[1:-1]


    def assemble_matrices(self):
        """Compute and return the matrices M, K and C"""
        n, h = self.number_interior, self.x_step
        tri = lambda a,b,c: sp.sparse.diags([a, b, c], [-1, 0, 1], shape=(n, n), format="csc") # Specific Scipy-friendly format

        M = (h / 6.0) * tri(1.0, 4.0, 1.0)
        K = (1.0 / h) * tri(-1.0, 2.0, -1.0)
        C = self._eval_C

        return M, K, C


    def integrate(self,
                  u0 : np.ndarray,
                  rhs : callable,
                  t0 : float | int = 0.,
                  dt : float | int = 1e-4,
                  number_steps : int = 1000,
                  save_every : int = 10):
        # Spatial parameters
        u = u0.copy()
        u_history = np.zeros((self.number_interior, (number_steps // save_every)+1))
        u_history[:, 0] = u
        u_idx = 1
        # Temporal parameters
        t = t0
        t_history = [t0]

        # Apply Runge-Kutta integration
        t_start = time.perf_counter()
        for step in range(1, number_steps+1):
            k1 = rhs(u)
            k2 = rhs(u + 0.5*dt * k1)
            k3 = rhs(u + 0.5*dt * k2)
            k4 = rhs(u + dt * k3)

            u = u + dt/6.0 * (k1 + 2.0*k2 + 2.0*k3 + k4)
            t += dt

            if step % save_every == 0 and t >= t0:
                u_history[:, u_idx] = u
                u_idx += 1
                t_history.append(t)

        t_elapsed = time.perf_counter() - t_start
        time_metrics = {"Elapsed": t_elapsed}

        return u_history, t_history, time_metrics


    def store(self, u_history: np.ndarray, t_history, path: str | Path, **metadata):
        """Save FOM trajectory, time grid, spatial grid, and optional metadata to .npz."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "u_history": np.asarray(u_history, dtype=np.float64),
            "t_history": np.asarray(t_history, dtype=np.float64),
            "x": self.x,
            "L": np.array(self.L, dtype=np.float64),
            "x_step": np.array(self.x_step, dtype=np.float64),
        }
        for k, v in metadata.items():
            payload[k] = np.asarray(v)
        np.savez(path, **payload)
        return
