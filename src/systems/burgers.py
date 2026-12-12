"""Burgers Equation implementation"""
import numpy as np

from src.systems.abstract import System
from src.solvers import FEM, ROM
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

        self.solver = FEM_1D(self.params["FEM"])
        self.x = self.solver.x
        self.M, self.C, self.K = self.solver.assemble_matrices()
        self.M_inv = MatrixInverse(self.M)

        self.rhs = self._get_rhs_equation()


    def _get_weak_form_rhs(self):
        return lambda u, u0, pe: - (self.C(u) @ u + self.K @ u / pe)


    def _get_rhs_equation(self):
        return lambda u, u0, pe: - self.M_inv @ (self.C(u) @ u + self.K @ u /pe)


    def get_initial_condition(self):
        x0_min, x0_max = self.x0_range
        w0_min, w0_max = self.w0_range
        x0 = np.random.uniform(x0_min, x0_max, size=self.n_samples)
        w0 = np.random.uniform(w0_min, w0_max, size=self.n_samples)
        u0 = np.exp(-((self.x[None, :] - x0[:, None]) ** 2) / (2 * w0[:, None] ** 2))
        return u0


    def get_params(self):
        peclet_low, peclet_high = self.params["peclet_range"]
        return np.random.uniform(peclet_low, peclet_high, size=self.n_samples)


    def solve_exact(self, u0, peclet):
        assert self.dt <= self.solver.h ** 2 * peclet / 6, f"dt too large for Pe={peclet}"
        assert peclet * self.solver.h / 2 <= 1, f"Mesh Peclet too large for Pe={peclet}"
        return self.solver.integrate(u0=u0,
                                     rhs=lambda u: self.rhs(u, u0, peclet),
                                     dt=self.dt,
                                     number_steps=self.number_steps,
                                     params={"Pe": peclet},
                                     save_every=self.save_every)