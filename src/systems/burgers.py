"""Burgers Equation implementation"""
import numpy as np

from src.systems.abstract import System
from src.solvers import FEM_1D
from src.utils import MatrixInverse


class BurgersSystem(System):

    def __init__(self, params, *args, **kwargs):
        super().__init__(params, *args, **kwargs)

        self.x0_range = self.params["initial_condition"]["x0_range"]
        self.w0_range = self.params["initial_condition"]["w0_range"]
        self.n_samples = self.params["n_samples"]
        self.dt = self.params["dt"]
        self.t_final = self.params["t_final"]
        self.number_steps = round(self.t_final / self.dt)
        self.dtau = self.params["dtau"]
        self.save_every = round(self.dtau / self.dt)
        self.initial_condition_type = self.params["initial_condition"]["type"]

        self.solver = FEM_1D(params=self.params["FEM"])
        self.x = self.solver.x
        self.M, self.K, self.C = self.solver.assemble_matrices()
        self.M_inv = MatrixInverse(self.M)

        self.rhs = self._get_rhs_equation()


    def _get_weak_form_rhs(self):
        return lambda u, u0, pe: - (self.C(u) + self.K @ u / pe)


    def _get_rhs_equation(self):
        return lambda u, u0, pe: - (self.M_inv @ (self.C(u) + self.K @ u /pe))


    def get_initial_condition(self):
        x0_min, x0_max = self.x0_range
        w0_min, w0_max = self.w0_range
        x0 = np.random.uniform(x0_min, x0_max, size=self.n_samples)
        w0 = np.random.uniform(w0_min, w0_max, size=self.n_samples)

        # Create initial condition
        if self.initial_condition_type == "gaussian":
            # Gaussian bump
            u0 = np.exp(-((self.x[None, :] - x0[:, None]) ** 2) / (2 * w0[:, None] ** 2))
        elif self.initial_condition_type == "sine":
            # Sine wave
            u0 = np.sin(np.pi * (self.x[None, :] - x0[:, None]) / w0[:, None])
        else:
            raise ValueError(f"Unknown initial condition type: {self.initial_condition_type}")
        return u0


    def get_params(self):
        peclet_low, peclet_high = self.params["peclet_range"]
        return np.random.uniform(peclet_low, peclet_high, size=self.n_samples)


    def solve_exact(self, u0, peclet, t0 : float | int = 0.0):
        assert self.dt <= self.solver.x_step ** 2 * peclet / 6, f"dt: {self.dt} too large for Pe={peclet}. Required {self.solver.x_step ** 2 * peclet / 6}"
        assert peclet * self.solver.x_step / 2 <= 1, f"Mesh Peclet too large for Pe={peclet}"
        return self.solver.integrate(u0=u0,
                                     rhs=lambda u: self.rhs(u, u0, peclet),
                                     t0=t0,
                                     dt=self.dt,
                                     number_steps=self.number_steps,
                                     save_every=self.save_every)


if __name__ == "__main__":
    params = {
        "seed": 42,
        "n_samples": 2,
        "dt": 1e-4,
        "t_final": 0.5,
        "dtau": 0.01,
        "peclet_range": (10.0, 200.0),
        "initial_condition": {
            "type": "gaussian",
            "x0_range": (0.2, 0.25),
            "w0_range": (0.03, 0.05),
        },
        "FEM": {
            "domain": (0.0, 1.0),
            "number_points": 201,
        },
    }

    system = BurgersSystem(params)
    u0_batch = system.get_initial_condition()
    pe_batch = system.get_params()

    u_hist, t_hist, metrics = system.solve_exact(u0=u0_batch[0], peclet=float(pe_batch[0]))
    print(f"Burgers FOM done | Pe={pe_batch[0]:.2f} | u_hist={u_hist.shape} | "
          f"t=[{t_hist[0]:.2f}, {t_hist[-1]:.2f}] ({len(t_hist)} snaps) | "
          f"elapsed={metrics['Elapsed']:.3f}s")