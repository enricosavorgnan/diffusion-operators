"""Reduced-Order Model pipelines"""
import json
from pathlib import Path
import time
import numpy as np
import scipy as sp
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.systems import *


class ROM:
    """Classic Linear ROM"""
    def __init__(self, params : dict, *args, **kwargs):
        self.params = params
        self.number_modes = self.params["number_modes"]
        self.basis_mode = self.params["basis_mode"]
        self.deim_use = self.params["deim_use"]
        self.deim_modes = self.params["deim_modes"]

        # Populated during offline
        self.system = None
        self.snapshots = None
        self.S = None

        self.eigenvals = None
        self.eigenvect = None
        self.V = None
        self.K_reduced = None
        self.C_reduced = None
        self._deim_ops = None


    def _pod(self):
        """Compute M-orthonormal basis V (V^T M V = I_N) via method of snapshots."""
        number_snapshots = self.S.shape[1]

        # Compute Correlation Matrix
        Corr = 1.0/number_snapshots * (self.S.T @ (self.system.M @ self.S))
        Corr = 0.5 * (Corr + Corr.T)

        # Solve Eigenvalue-Eigenvector problem
        self.eigenvals, self.eigenvect = np.linalg.eigh(Corr)

        # Sort eigenvalues
        idx = np.argsort(self.eigenvals)[::-1]
        self.eigenvals = self.eigenvals[idx]
        self.eigenvect = self.eigenvect[:, idx]

        evals = np.maximum(self.eigenvals, 0.0)
        total_energy = float(np.sum(evals[:self.number_modes]) / np.sum(evals))
        print(f"Total Energy: {total_energy}")

        # Project and keep modes
        positive = self.eigenvals > 1e-14 * self.eigenvals[0]
        number_positive = int(np.sum(positive))
        V_full = (self.S @ self.eigenvect[:, :number_positive]) / np.sqrt(number_snapshots * self.eigenvals[:number_positive])
        self.V = V_full[:, :self.number_modes]

        return


    def _greedy_sampling(self):
        """Compute M-orthonormal basis V (V^T M V = I_N) via greedy sampling."""
        raise NotImplementedError


    def _galerkin_projection(self):
        """Project linear operators: K_reduced and C_reduced, if C_reduced is independent of u."""
        if isinstance(self.system, (KuramotoSystem, KdvSystem)):
            self.K_reduced = None
            self.C_reduced = None
            return
        self.K_reduced = self.V.T @ (self.system.K @ self.V)
        if isinstance(self.system, AdvectionSystem):
            C = self.C(np.ones_like(self.system.solver.number_points))
            self.C_reduced = self.V.T @ C @ self.V
        return


    def _deim(self):
        """SVD on nonlinear snapshots + greedy indices + local stencil S_m."""
        # SVD computation
        number_snapshots = self.S.shape[1]
        C_evals = np.column_stack([self.system.C(self.S[:, k]) for k in range(number_snapshots)])
        U, S, _ = np.linalg.svd(C_evals, full_matrices=False)
        G = U[:, :self.deim_modes]

        # Greedy Index selection
        p_idx = np.zeros(self.deim_modes, dtype=int)
        p_idx[0] = int(np.argmax(np.abs(G[:,0])))
        for j in range(1, self.deim_modes):
            c = np.linalg.solve(G[p_idx[:j], :j], G[p_idx[:j], j])
            r = G[:, j] - G[:, :j] @ c
            p_idx[j] = int(np.argmax(np.abs(r)))
        P = G[p_idx, :]
        P_inv = np.linalg.inv(P)
        bounds = np.linalg.norm(P_inv, ord=2)

        # Local FEM stencil S_m:
        # each node p only depends on {p-1, p, p+1} since we are using Hat Functions
        n_interior = self.S.shape[0]
        stencil_set = set()
        for p in p_idx:
            for offset in (-1, 0, 1):
                nbr = p + offset
                if 0 <= nbr < n_interior:
                    stencil_set.add(nbr)
        S_m = np.array(sorted(stencil_set), dtype=int)

        # Map global node idx to positions in u_pad
        pos_map = {node: idx for idx, node in enumerate(S_m)}
        idx_left = np.array([pos_map.get(p - 1, len(S_m)) for p in p_idx], dtype=int)
        idx_center = np.array([pos_map[p] for p in p_idx], dtype=int)
        idx_right = np.array([pos_map.get(p + 1, len(S_m)) for p in p_idx], dtype=int)

        # Precompute offline DEIM operators
        D_deim = self.V.T @ (G @ P_inv)        # (N, m): projects m local nonlinear values to R^N
        V_stencil = self.V[S_m, :]             # (|S_m|, N): lifts reduced state only to stencil nodes

        self._deim_ops = {
            "p_idx": p_idx,
            "S_m": S_m,
            "idx_left": idx_left,
            "idx_center": idx_center,
            "idx_right": idx_right,
            "D_deim": D_deim,
            "V_stencil": V_stencil,
            "bounds": bounds,
        }

        # Verify local stencil matches full FEM convection to machine precision
        assert np.max(np.abs(C_evals[p_idx, 0] - self._eval_C_local(self.S[S_m, 0]))) < 1e-13, "Local DEIM stencil mismatch!"
        return



    def _eval_C_local(self, u_stencil: np.ndarray) -> np.ndarray:
        """Evaluate Galerkin convection (\int u u_x phi_p dx) only at the DEIM nodes."""
        ops = self._deim_ops
        u_pad = np.empty(len(ops["S_m"]) + 1, dtype=np.float64)
        u_pad[:-1] = u_stencil
        u_pad[-1] = 0.0  # Homogeneous Dirichlet boundary value

        u_left = u_pad[ops["idx_left"]]
        u_center = u_pad[ops["idx_center"]]
        u_right = u_pad[ops["idx_right"]]

        du_left_el = u_center - u_left
        du_right_el = u_right - u_center

        C_local = np.zeros(self.deim_modes, dtype=np.float64)
        for s, w in zip(self.system.solver._gp_s, self.system.solver._gp_w):
            # Left element [p-1, p]: phi_p = s
            u_q_left = u_left * (1.0 - s) + u_center * s
            C_local += w * u_q_left * du_left_el * s
            # Right element [p, p+1]: phi_p = 1 - s
            u_q_right = u_center * (1.0 - s) + u_right * s
            C_local += w * u_q_right * du_right_el * (1.0 - s)
        return C_local


    def _compute_reduced_rhs(self, u: np.ndarray, peclet):
        if isinstance(self.system, (KuramotoSystem, KdvSystem)):
            return self.V.T @ self.system.weak_rhs(self.V @ u, None, peclet)
        if self.deim_use:
            u_stencil = self._deim_ops["V_stencil"] @ u
            C_projected = self._deim_ops["D_deim"] @ self._eval_C_local(u_stencil)
        else:
            C_projected = self.V.T @ self.system.C(self.V @ u)
        return -(C_projected + (self.K_reduced @ u) / peclet)


    def compute_metrics(self,
                        u_pred: np.ndarray,
                        u_true: np.ndarray,
                        fom_time: float | None = None,
                        rom_time: float | None = None) -> dict:
        """Compute reconstruction accuracy, subspace floor, and ROM diagnostics."""
        M = self.system.M
        diff = u_pred - u_true

        # Space-time M-norm helper
        m_norm = lambda U: float(np.sqrt(max(np.sum(U * (M @ U)), 0.0)))

        # M-norm errors, overall & per-timestep
        rel_m_error = m_norm(diff) / (m_norm(u_true) + 1e-14)
        num_t = np.sqrt(np.maximum(np.sum(diff * (M @ diff), axis=0), 0.0))
        den_t = np.sqrt(np.maximum(np.sum(u_true * (M @ u_true), axis=0), 0.0))
        rel_m_error_t = num_t / (den_t + 1e-15)

        # Best possible POD projection floor on u_true (truncation vs dynamics error)
        u_proj = self.V @ (self.V.T @ (M @ u_true))
        projection_error = m_norm(u_proj - u_true) / (m_norm(u_true) + 1e-14)

        # L1, L2 and MSE
        mse = float(np.mean(diff ** 2))
        rel_l2_error = float(np.linalg.norm(diff) / (np.linalg.norm(u_true) + 1e-15))
        max_abs_error = float(np.max(np.abs(diff)))

        # Orthogonality diagnostic
        ortho_error = float(np.max(np.abs(self.V.T @ (M @ self.V) - np.eye(self.number_modes))))

        metrics = {"rel_m_error": rel_m_error,
                   "rel_m_error_t": rel_m_error_t,
                   "projection_error": projection_error,
                   "mse": mse,
                   "rel_l2_error": rel_l2_error,
                   "max_abs_error": max_abs_error,
                   "ortho_error": ortho_error}

        # DEIM reconstruction
        if self.deim_use and self._deim_ops is not None:
            metrics["deim_bound"] = float(self._deim_ops["bounds"])
        if fom_time is not None and rom_time is not None and rom_time > 0:
            metrics["speedup"] = float(fom_time / rom_time)

        return metrics


    def fit(self, system: System, snapshots):
        # Build Snapshot Matrix
        self.system = system
        self.S = np.hstack(snapshots)

        # Compute ROM matrices and DEIM if required
        if self.basis_mode == "POD":
            self._pod()
        else:
            self._greedy_sampling()
        self._galerkin_projection()
        if self.deim_use is True:
            self._deim()

        return


    def predict(self, u0: np.ndarray, peclet: float, t0: float = 0.0):
        """Online stage: project in R^N, integrate with RK4, and lift back"""
        dt = self.system.dt
        number_steps = self.system.number_steps
        save_every = self.system.save_every

        # Projection of initial condition into reduced space
        u = self.V.T @ (self.system.M @ np.asarray(u0, dtype=np.float64))
        u_history = np.zeros((self.number_modes, (number_steps // save_every) + 1), dtype=np.float64)
        u_history[:, 0] = u
        snap_idx = 1

        t = t0
        t_history = [t0]

        # Reduce RHS
        rhs = lambda u_curr: self._compute_reduced_rhs(u_curr, peclet)

        # RK4 integration
        t_start = time.perf_counter()
        for step in range(1, number_steps + 1):
            k1 = rhs(u)
            k2 = rhs(u + 0.5*dt * k1)
            k3 = rhs(u + 0.5*dt * k2)
            k4 = rhs(u + dt * k3)

            u = u + dt/6.0*(k1 + 2.0*k2 + 2.0*k3 + k4)
            t += dt

            if step % save_every == 0:
                u_history[:, snap_idx] = u
                snap_idx += 1
                t_history.append(t)
        t_elapsed = time.perf_counter() - t_start

        # Lift back to full FEM space
        u_history = self.V @ u_history
        time_metrics = {"Elapsed": t_elapsed}

        return u_history, t_history, time_metrics


    def save(self, path: str | Path):
        """Save offline ROM basis and reduced operators to a .npz checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model_name": np.array(type(self).__name__),
            "params_json": np.array(json.dumps(self.params, default=str)),
            "V": self.V,
            "eigenvals": self.eigenvals,
            "number_modes": np.array(self.number_modes, dtype=int),
            "deim_use": np.array(self.deim_use, dtype=bool),
            "deim_modes": np.array(self.deim_modes, dtype=int),
        }
        if self.K_reduced is not None:
            payload["K_reduced"] = self.K_reduced
        if self.C_reduced is not None:
            payload["C_reduced"] = self.C_reduced
        if self.deim_use and self._deim_ops is not None:
            for k, v in self._deim_ops.items():
                payload[f"deim_{k}"] = np.asarray(v)

        np.savez(path, **payload)
        return


    def load(self, path: str | Path, system: System = None):
        """Load ROM basis and reduced operators from a .npz checkpoint."""
        with np.load(path, allow_pickle=False) as data:
            self.V = data["V"]
            self.eigenvals = data["eigenvals"]
            self.K_reduced = data["K_reduced"] if "K_reduced" in data else None
            self.number_modes = int(data["number_modes"])
            self.deim_use = bool(data["deim_use"])
            self.deim_modes = int(data["deim_modes"])
            self.C_reduced = data["C_reduced"] if "C_reduced" in data else None

            if self.deim_use and "deim_D_deim" in data:
                self._deim_ops = {
                    "p_idx": data["deim_p_idx"],
                    "S_m": data["deim_S_m"],
                    "idx_left": data["deim_idx_left"],
                    "idx_center": data["deim_idx_center"],
                    "idx_right": data["deim_idx_right"],
                    "D_deim": data["deim_D_deim"],
                    "V_stencil": data["deim_V_stencil"],
                    "bounds": float(data["deim_bounds"]),
                }
            else:
                self._deim_ops = None

        if system is not None:
            self.system = system
        return



class NIROM(ROM):
    """Non-Intrusive ROM using RBF"""

    def __init__(self, params: dict, *args, **kwargs):
        rom_params = {"basis_mode": "POD",
                      "deim_use": False,
                      "deim_modes": 0,
                      **params}
        super().__init__(rom_params, *args, **kwargs)

        self.regressor_type = params["regressor"]
        self.length_scale = params["length_scale"]
        self.reg = params["L2_reg"]

        # Populated offline
        self.X_min = None                   # Input normalization bounds
        self.X_max = None
        self.X_train = None                 # Normalized (N_s, d_in)
        self.U_N_train = None               # Latent coords (N_s, N)
        self.rbf_weights = None             # (N_s, N) if RBF
        self.gpr_models = None              # list of N tuples if GPR
        self.normalizer = None

    @staticmethod
    def _sq_dists(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Pairwise squared Euclidean distance matrix."""
        diff = X1[:, None, :] - X2[None, :, :]
        return np.sum(diff ** 2, axis=-1)

    def _normalize_inputs(self, X_raw: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.X_min = X_raw.min(axis=0)
            self.X_max = X_raw.max(axis=0)
        span = np.where(self.X_max > self.X_min, self.X_max - self.X_min, 1.0)
        return (X_raw - self.X_min) / span

    # Regressors
    def _fit_rbf(self):
        Phi = np.exp(-self._sq_dists(self.X_train, self.X_train) / (2.0 * self.length_scale**2))
        self.rbf_weights = np.linalg.solve(Phi + self.reg * np.eye(len(self.X_train)), self.U_N_train)

    def _predict_rbf(self, X_test: np.ndarray) -> np.ndarray:
        Phi = np.exp(-self._sq_dists(X_test, self.X_train) / (2.0 * self.length_scale ** 2))
        return Phi @ self.rbf_weights

    def _fit_gpr_mode(self, bound_idx: int):
        raise NotImplementedError

    def _predict_gpr_mode(self, X_test: np.ndarray, model) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


    def fit(self, system: System, snapshots: list[np.ndarray], X_raw: np.ndarray):
        """
        Offline stage:
          1. Compute POD basis V
          2. Encode snapshots to latent coords: U_N = S^T M V
          3. Fit RBF or GPR
        """
        self.system = system
        self.S = np.hstack(snapshots)

        # Compute POD
        t0_start = time.perf_counter()
        self._pod()

        # Encode snapshots and normalize
        self.U_N_train = self.S.T @ (self.system.M @ self.V)
        self.X_train = self._normalize_inputs(X_raw, fit=True)

        # Fit regressors
        if self.regressor_type == "rbf":
            self._fit_rbf()
            t0_end = time.perf_counter()
        else:
            t0_start = time.perf_counter()
            self.gpr_models = [self._fit_gpr_mode(j) for j in range(self.number_modes)]
            t0_end = time.perf_counter()

        time_metrics = {"Elapsed": t0_end-t0_start}
        return time_metrics


    def predict(self, X_raw_test: np.ndarray):
        """
        Online stage:
          Normalize X_raw_test (n_saved, d_in), predict latent coords A_pred (n_saved, N)
          and reconstruct u_history = V @ A_pred.T  (n_interior, n_saved).
          For GPR, also optionally returns spatial std: sqrt((V**2) @ (std_pred.T**2))
        """
        X_test = self._normalize_inputs(X_raw_test, fit=False)

        if self.regressor_type == "rbf":
            t0_start = time.perf_counter()
            weight_pred = self._predict_rbf(X_test)
            u_pred = self.V @ weight_pred.T
            t0_end = time.perf_counter()
            t_pred = X_raw_test[:, -1]
            metrics = {"Elapsed": t0_end - t0_start}
        else:
            t0_start = time.perf_counter()
            _ = [self._predict_gpr_mode(X_test, j) for j in range(self.number_modes)]
            t0_end = time.perf_counter()
            metrics = {"Elapsed": t0_end - t0_start}

        return u_pred, t_pred, metrics


    def save(self, path: str | Path):
        """Save NIROM basis, normalization bounds, and RBF/GPR parameters to .npz."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {"model_name": np.array(type(self).__name__),
                   "params_json": np.array(json.dumps(self.params, default=str)),
                   "V": self.V,
                   "eigenvals": self.eigenvals,
                   "number_modes": np.array(self.number_modes, dtype=int),
                   "regressor_type": np.array(self.regressor_type),
                   "length_scale": np.array(self.length_scale, dtype=float),
                   "reg": np.array(self.reg, dtype=float),
                   "X_min": self.X_min,
                   "X_max": self.X_max,
                   "X_train": self.X_train}
        if self.rbf_weights is not None:
            payload["rbf_weights"] = self.rbf_weights

        np.savez(path, **payload)
        return


    def load(self, path: str | Path, system: System = None):
        """Load NIROM basis, normalization bounds, and RBF/GPR parameters from .npz."""
        with np.load(path, allow_pickle=False) as data:
            self.V = data["V"]
            self.eigenvals = data["eigenvals"]
            self.number_modes = int(data["number_modes"])
            self.regressor_type = str(data["regressor_type"])
            self.length_scale = float(data["length_scale"])
            self.reg = float(data["reg"])
            self.X_min = data["X_min"]
            self.X_max = data["X_max"]
            self.X_train = data["X_train"]
            self.rbf_weights = data["rbf_weights"] if "rbf_weights" in data else None

        if system is not None:
            self.system = system
        return



class QuadraticROM(ROM):
    """Quadratic Manifold ROM"""
    def __init__(self, *args, **kwargs):
        pass



class AutoencoderROM(nn.Module, NIROM):
    """Autoencoder-based ROM"""

    def __init__(self, params: dict, *args, **kwargs):
        nn.Module.__init__(self)
        rom_params = {"number_modes": params["r_pod"],
                      # Pre-compression POD rank r (e.g. 25)
                      "basis_mode": "POD",
                      "deim_use": False,
                      "deim_modes": 0,
                      **params}
        NIROM.__init__(self, rom_params, *args, **kwargs)

        self.r_pod = params["r_pod"]                # Intermediate POD dimension r
        self.latent_dim = params["latent_dim"]      # Bottleneck dimension N (e.g. 2)
        self.do_intrusive = params["do_intrusive"]  # True | False
        self.epochs = params["train"]["epochs"]
        self.lr = params["train"]["lr"]
        self.batch_size = params["train"]["batch_size"]
        self.device = params["train"]["device"]
        self.weight_decay = params["train"]["weight_decay"]

        # MLP encoder/decoder.
        # Tanh guarantees well behaviour of Jacobians
        self.encoder = nn.Sequential(
            nn.Linear(self.r_pod, 32), nn.Tanh(),
            nn.Linear(32, 16), nn.Tanh(),
            nn.Linear(16, self.latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, 16), nn.Tanh(),
            nn.Linear(16, 32), nn.Tanh(),
            nn.Linear(32, self.r_pod),
        )
        self.double()  # match other methods precision

        # Populated offline for non-intrusive mode
        self.X_min = None
        self.X_max = None
        self.X_train = None
        self.rbf_weights = None
        self.length_scale = params.get("length_scale", 0.35)
        self.reg = params.get("L2_reg", 1e-7)


    def encode(self, u: torch.Tensor) -> torch.Tensor:
        return self.encoder(u)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(u))


    def _train_autoencoder(self, A_train: np.ndarray) -> list[float]:
        """Train encoder/decoder on A_train (N_s, r) with Adam + MSE (= exact M-norm loss)."""
        self.to(self.device)
        # Convert data to Torch and create dataset
        A_train = torch.tensor(A_train, dtype=torch.float64).to(self.device)
        loader = DataLoader(TensorDataset(A_train), batch_size=self.batch_size, shuffle=True)
        optim = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.MSELoss()

        losses = []
        self.train()
        t0_start = time.perf_counter()
        for epoch in range(self.epochs):
            loss_epoch = []
            for (batch,) in loader:
                preds = self(batch)
                loss = criterion(batch, preds)
                optim.zero_grad()
                loss.backward()
                optim.step()

                loss_epoch.append(loss.item())
            losses.append(float(np.mean(loss_epoch)))
        t0_end = time.perf_counter()

        metrics = {"Elapsed": t0_end-t0_start, "Losses": losses}
        return metrics


    def fit(self, system: System, snapshots: list[np.ndarray], X_raw: np.ndarray | None = None):
        """
        1. Run inherited self._pod() -> V_r (n_interior, r_pod)
        2. Project snapshots: A_r_train = (V_r^T M S).T  (N_s, r_pod)
        3. Train autoencoder on A_r_train
        4. If mode == "non_intrusive": encode Z_train and fit RBF (or GPR) on X_raw -> Z_train
           If mode == "intrusive":     precompute K_reduced = V_r^T K V_r via self._galerkin_projection()
        """
        self.system = system
        self.S = np.hstack(snapshots)

        self._pod()

        # Project Snapshots
        A_train = (self.V.T @ (self.system.M @ self.S)).T
        metrics = self._train_autoencoder(A_train=A_train)

        if self.do_intrusive is True:
            self._galerkin_projection()
        else:
            self.eval()
            with torch.no_grad():
                A_t = torch.tensor(A_train, dtype=torch.float64, device=self.device)
                self.U_N_train = self.encode(A_t).cpu().numpy()  # (N_s, latent_dim)
                self.X_train = self._normalize_inputs(X_raw, fit=True)
                self._fit_rbf()

        return metrics


    def _manifold_rhs(self, z: np.ndarray, peclet: float) -> np.ndarray:
        """Intrusive Manifold Galerkin RHS: solve (J_D^T J_D + eps I) dz/dt = J_D^T F(D(z))."""
        z = torch.tensor(z, dtype=torch.float64, device=self.device)

        # Decode latent state
        with torch.no_grad():
            a = self.decode(z).cpu().numpy()

        # Compute decoder Jacobian
        J = torch.autograd.functional.jacobian(self.decode, z).detach().cpu().numpy()

        # Evaluate RHS in POD space
        u = self.V @ a
        weak_rhs = self.system._get_weak_form_rhs()
        F = self.V.T @ weak_rhs(u, None, peclet)

        # Solve normal equations for dz
        G = J.T @ J + 1e-12 * np.eye(self.latent_dim)
        return np.linalg.solve(G, J.T @ F)



    def predict(self,
                u0: np.ndarray | None = None,
                peclet: float | None = None,
                X_raw_test: np.ndarray | None = None,
                t0: float = 0.0):
        """
        - non_intrusive: normalize X_raw_test -> predict Z_pred -> decode A_r -> u_pred = V_r @ A_r.T
        - intrusive:     encode z0 = E(V_r^T M u0) -> RK4 with _manifold_rhs -> decode -> u_pred = V_r @ A_r.T
        """
        self.eval()

        if self.do_intrusive:
            dt = self.system.dt
            number_steps = self.system.number_steps
            save_every = self.system.save_every

            a0 = self.V.T @ (self.system.M @ np.asarray(u0, dtype=np.float64))
            with torch.no_grad():
                z = self.encode(torch.tensor(a0, dtype=torch.float64, device=self.device)).cpu().numpy()

            n_saved = (number_steps // save_every) + 1
            z_history = np.zeros((self.latent_dim, n_saved), dtype=np.float64)
            z_history[:, 0] = z
            snap_idx = 1

            t = t0
            t_history = [t0]
            rhs = lambda z_curr: self._manifold_rhs(z_curr, peclet)

            # RK4 steps in latent space
            t_start = time.perf_counter()
            for step in range(1, number_steps + 1):
                k1 = rhs(z)
                k2 = rhs(z + 0.5*dt * k1)
                k3 = rhs(z + 0.5*dt * k2)
                k4 = rhs(z + dt * k3)

                z = z + dt/6.0*(k1 + 2.0*k2 + 2.0*k3 + k4)
                t += dt

                if step % save_every == 0:
                    z_history[:, snap_idx] = z
                    snap_idx += 1
                    t_history.append(t)

            with torch.no_grad():
                z_hist_t = torch.tensor(z_history.T, dtype=torch.float64, device=self.device)
                A_pred = self.decode(z_hist_t).cpu().numpy()
            u_pred = self.V @ A_pred.T
            t_pred = np.array(t_history)
            t_elapsed = time.perf_counter() - t_start

        else:
            t_start = time.perf_counter()
            X_test_norm = self._normalize_inputs(X_raw_test, fit=False)
            Z_pred = self._predict_rbf(X_test_norm)
            with torch.no_grad():
                Z_t = torch.tensor(Z_pred, dtype=torch.float64, device=self.device)
                A_pred = self.decode(Z_t).cpu().numpy()
            u_pred = self.V @ A_pred.T
            t_pred = X_raw_test[:, -1]
            t_elapsed = time.perf_counter() - t_start

        return u_pred, t_pred, {"Elapsed": t_elapsed}


    def save(self, path: str | Path):
        """Save .pt checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model_name": type(self).__name__,
            "params": self.params,
            "state_dict": self.state_dict(),
            "r_pod": self.r_pod,
            "latent_dim": self.latent_dim,
            "do_intrusive": self.do_intrusive,
            "V": self.V,
            "eigenvals": self.eigenvals,
            "K_reduced": self.K_reduced,
            "C_reduced": self.C_reduced,
            "X_min": self.X_min,
            "X_max": self.X_max,
            "X_train": self.X_train,
            "rbf_weights": self.rbf_weights,
            "length_scale": self.length_scale,
            "reg": self.reg,
        }
        torch.save(payload, path)
        return

    def load(self, path: str | Path, system: System = None):
        """Load .pt checkpoint."""
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.load_state_dict(payload["state_dict"])
        self.to(self.device)

        self.r_pod = payload["r_pod"]
        self.latent_dim = payload["latent_dim"]
        self.do_intrusive = payload["do_intrusive"]
        self.V = payload["V"]
        self.eigenvals = payload["eigenvals"]
        self.K_reduced = payload["K_reduced"]
        self.C_reduced = payload["C_reduced"]
        self.X_min = payload["X_min"]
        self.X_max = payload["X_max"]
        self.X_train = payload["X_train"]
        self.rbf_weights = payload["rbf_weights"]
        self.length_scale = payload["length_scale"]
        self.reg = payload["reg"]

        if system is not None:
            self.system = system
        return

