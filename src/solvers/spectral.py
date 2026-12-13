"""1D Pseudo-Spectral solver with 2/3 dealiasing and Integrating-Factor RK4 (IFRK4)."""
from collections.abc import Callable
from pathlib import Path
import time
import numpy as np
import scipy.sparse as sp


class PseudoSpectral:
    def __init__(self,
                 params: dict,
                 *args, **kwargs):
        self.params = params

        self.x0_min, self.x0_max = self.params["domain"]
        self.L = self.x0_max - self.x0_min
        self.number_points = self.params["number_points"]
        self.x_step = self.L / self.number_points

        self.x = np.linspace(self.x0_min, self.x0_max, self.number_points, endpoint=False, dtype=np.float64)

        # Fourier angular wavenumbers
        self.freqs = np.fft.rfftfreq(self.number_points, d=self.x_step)
        self.k = 2.0 * np.pi * self.freqs

        # Allow only the first 2/3 of the Fourier modes to avoid aliasing in nonlinear terms
        self.dealias = (np.arange(len(self.k)) <= self.number_points // 3).astype(np.float64)

    def eval_convection(self, u_hat: np.ndarray) -> np.ndarray:
        """Evaluate convection -0.5 * d/dx(u^2) in Fourier space."""
        u_reconstructed = np.fft.irfft(u_hat, n=self.number_points)
        u2_hat = np.fft.rfft(u_reconstructed * u_reconstructed) * self.dealias
        return -0.5j * self.k * u2_hat


    def assemble_mass(self) -> sp.csc_matrix:
        """Mass matrix M = dx * I (for M-weighted POD & metrics)."""
        return sp.eye(self.number_points, format="csc", dtype=np.float64) * self.x_step


    def integrate(self,
                  u0: np.ndarray,
                  linear_term: np.ndarray | Callable,
                  nonlinear_rhs: Callable | None = None,
                  t0: float | int = 0.,
                  dt: float | int = 1e-2,
                  number_steps: int = 1000,
                  save_every: int = 10,
                  warmup_steps: int = 0,
                  zero_mean: bool = False):
        """
        Integrate d(u_hat)/dt = L_k * u_hat + N(u_hat) using IFRK4.
        - linear_term:     1D array L_k matching self.k, or callable linear_term(k) -> L_k.
        - nonlinear_rhs: callable N(u_hat) -> d(u_hat)/dt
        """
        # Resolve linear Fourier multiplier L_k and nonlinear RHS
        L_k = linear_term(self.k) if callable(linear_term) else linear_term
        non_L = self.eval_convection if nonlinear_rhs is None else nonlinear_rhs

        # Integrating-factor exponentials: E = exp(L_k * dt / 2), E2 = exp(L_k * dt)
        E = np.exp(0.5 * dt * L_k)
        E2 = E * E

        # Transform initial condition to Fourier space
        u_hat = np.fft.rfft(np.asarray(u0, dtype=np.float64)) * self.dealias
        if zero_mean:
            u_hat[0] = 0.0

        def _ifrk4_step(state_hat: np.ndarray) -> np.ndarray:
            k1 = dt * non_L(state_hat)
            k2 = dt * non_L(E * (state_hat + 0.5 * k1))
            k3 = dt * non_L(E * state_hat + 0.5 * k2)
            k4 = dt * non_L(E2 * state_hat + E * k3)
            return (E2 * state_hat + (E2 * k1 + 2.0 * E * (k2 + k3) + k4) / 6.0) * self.dealias

        # Optional warmup
        # Reach the KS chaotic attractor before recording
        for _ in range(warmup_steps):
            u_hat = _ifrk4_step(u_hat)

        # Allocate snapshot storage
        n_saved = (number_steps // save_every) + 1
        u_history = np.zeros((self.number_points, n_saved), dtype=np.float64)
        u_history[:, 0] = np.fft.irfft(u_hat, n=self.number_points)
        u_idx = 1

        t = float(t0)
        t_history = [t]

        # Apply IFRK4 time integration
        t_start = time.perf_counter()
        for step in range(1, number_steps + 1):
            u_hat = _ifrk4_step(u_hat)
            t += dt

            if step % save_every == 0:
                u_history[:, u_idx] = np.fft.irfft(u_hat, n=self.number_points)
                u_idx += 1
                t_history.append(t)

        t_elapsed = time.perf_counter() - t_start
        assert np.isfinite(u_history).all(), "PseudoSpectral IFRK4 produced NaN, try smaller dt!"

        time_metrics = {"Elapsed": t_elapsed}
        return u_history, t_history, time_metrics


    def store(self, u_history: np.ndarray, t_history, path: str | Path, **metadata):
        """Save spectral trajectory, time grid, spatial grid, and optional metadata to .npz."""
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
