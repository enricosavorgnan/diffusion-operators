"""1D Kuramoto-Sivashinsky equation implementation with Pseudo-Spectral IFRK4."""
import numpy as np

from src.solvers import PseudoSpectral
from src.systems.abstract import System


class KuramotoSystem(System):

    def __init__(self, params: dict, *args, **kwargs):
        super().__init__(params, *args, **kwargs)

        self.n_samples = self.params["n_samples"]
        self.dt = self.params["dt"]
        self.t_final = self.params["t_final"]
        self.number_steps = round(self.t_final / self.dt)
        self.dtau = self.params["dtau"]
        self.save_every = round(self.dtau / self.dt)
        self.warmup_steps = self.params.get("warmup_steps", 0)
        self.zero_mean = self.params.get("zero_mean", True)
        self.initial_condition_type = self.params["initial_condition"]["type"]

        self.solver = PseudoSpectral(params=self.params["Spectral"])
        self.x = self.solver.x
        self.M = self.solver.assemble_mass()

        self.rhs = self._get_rhs_equation()
        self.weak_rhs = self._get_weak_form_rhs()


    def _linear_op(self, nu: float):
        """KS linear Fourier multiplier: L_k = k^2 - nu * k^4."""
        return lambda k: (k ** 2) - nu * (k ** 4)


    def _eval_rhs(self, u: np.ndarray, nu: float) -> np.ndarray:
        """Physical-space spectral RHS du/dt = -u*u_x - u_xx - nu*u_xxxx."""
        u_hat = np.fft.rfft(np.asarray(u, dtype=np.float64)) * self.solver.dealias
        L_k = (self.solver.k ** 2) - nu * (self.solver.k ** 4)
        du_hat = (L_k * u_hat + self.solver.eval_convection(u_hat)) * self.solver.dealias
        return np.fft.irfft(du_hat, n=self.solver.number_points)


    def _get_weak_form_rhs(self):
        """M-weighted weak-form RHS M du/dt (for M-orthogonal Galerkin projection)."""
        return lambda u, u0=None, nu=1.0: self.M @ self._eval_rhs(u, nu)


    def _get_rhs_equation(self):
        """Strong/ODE RHS du/dt in physical space."""
        return lambda u, u0=None, nu=1.0: self._eval_rhs(u, nu)


    def get_initial_condition(self) -> np.ndarray:
        """Sample periodic initial conditions of shape (n_samples, number_points)."""
        ic_cfg = self.params["initial_condition"]
        L = self.solver.L

        if self.initial_condition_type == "fourier":
            # Random superposition of periodic Fourier modes (standard KS / PDE-Refiner IC)
            n_modes = int(ic_cfg.get("n_modes", 10))
            modes = np.arange(1, n_modes + 1, dtype=np.float64)
            a_m = np.random.normal(0.0, 1.0, size=(self.n_samples, n_modes))
            b_m = np.random.normal(0.0, 1.0, size=(self.n_samples, n_modes))
            phases = 2.0 * np.pi * modes[:, None] * self.x[None, :] / L   # (n_modes, nx)
            u0 = (a_m @ np.cos(phases) + b_m @ np.sin(phases)) / np.sqrt(n_modes)
        elif self.initial_condition_type == "cosine":
            # Classic Kassam-Trefethen KS profile with optional random phase shift
            phase = np.random.uniform(0.0, 2.0 * np.pi, size=(self.n_samples, 1))
            theta = 2.0 * np.pi * self.x[None, :] / L + phase
            u0 = np.cos(theta) * (1.0 + np.sin(theta))
        else:
            raise ValueError(f"Unknown initial condition type: {self.initial_condition_type}")
        return u0


    def get_params(self) -> np.ndarray:
        """Sample viscosity parameter nu uniformly from nu_range, shape (n_samples,)."""
        nu_low, nu_high = self.params["nu_range"]
        return np.random.uniform(nu_low, nu_high, size=self.n_samples)


    def solve_exact(self, u0: np.ndarray, nu: float, t0: float | int = 0.0):
        """Integrate 1D KS equation via PseudoSpectral IFRK4. Returns (u_hist, t_hist, metrics)."""
        return self.solver.integrate(u0=u0,
                                     linear_term=self._linear_op(nu),
                                     t0=t0,
                                     dt=self.dt,
                                     number_steps=self.number_steps,
                                     save_every=self.save_every,
                                     warmup_steps=self.warmup_steps,
                                     zero_mean=self.zero_mean)


if __name__ == "__main__":
    params = {
        "seed": 42,
        "n_samples": 2,
        "dt": 0.02,
        "t_final": 20.0,
        "dtau": 0.2,
        "warmup_steps": 500,
        "zero_mean": True,
        "nu_range": (0.8, 1.2),
        "initial_condition": {
            "type": "fourier",
            "n_modes": 10,
        },
        "Spectral": {
            "domain": (0.0, 64.0),
            "number_points": 256,
        },
    }

    system = KuramotoSystem(params)
    u0_batch = system.get_initial_condition()
    nu_batch = system.get_params()

    u_hist, t_hist, metrics = system.solve_exact(u0=u0_batch[0], nu=float(nu_batch[0]))
    print(f"Kuramoto FOM done | nu={nu_batch[0]:.3f} | u_hist={u_hist.shape} | "
          f"t=[{t_hist[0]:.2f}, {t_hist[-1]:.2f}] ({len(t_hist)} snaps) | "
          f"range=[{u_hist.min():.2f}, {u_hist.max():.2f}] | "
          f"lapsed={metrics['Elapsed']:.3f}s")
