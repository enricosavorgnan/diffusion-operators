"""Trajectory generation, disk caching, train/val/test splitting, and PyTorch step loaders."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.systems.abstract import System


class StepDataset(Dataset):
    """
    Flattens trajectories u of shape (n_traj, nx, n_saved) into consecutive step pairs
    (u_prev, target, cond) in float32 for Neural Operators and PDERefiner.
    - u_prev, target: (1, nx)
    - cond:           (1,) physical parameter (Pe or nu)
    - target is normalized residual (u_next - u_prev) / s_out when residual=True.
    """

    def __init__(self,
                 u: np.ndarray,
                 params: np.ndarray,
                 stride: int = 1,
                 residual: bool = True,
                 s_out: float | None = None):
        # Subsample time axis by `stride`
        u_sub = np.asarray(u[:, :, ::stride], dtype=np.float32)
        u_prev = u_sub[:, :, :-1]                                   # (n_traj, nx, n_steps)
        u_next = u_sub[:, :, 1:]

        if residual:
            diff = u_next - u_prev
            self.s_out = float(np.std(diff)) + 1e-8 if s_out is None else float(s_out)
            targets = diff / self.s_out
        else:
            self.s_out = 1.0
            targets = u_next

        # Reorder to (n_traj, n_steps, 1, nx) for contiguous PyTorch 1D operator tensors
        self.u_prev = torch.from_numpy(np.ascontiguousarray(u_prev.transpose(0, 2, 1)[:, :, None, :]))
        self.targets = torch.from_numpy(np.ascontiguousarray(targets.transpose(0, 2, 1)[:, :, None, :]))
        self.cond = torch.from_numpy(np.asarray(params, dtype=np.float32).reshape(-1, 1))
        self.n_traj, self.n_steps = self.u_prev.shape[:2]

    def __len__(self) -> int:
        return self.n_traj * self.n_steps

    def __getitem__(self, idx: int):
        traj_i = idx // self.n_steps
        step_i = idx % self.n_steps
        return self.u_prev[traj_i, step_i], self.targets[traj_i, step_i], self.cond[traj_i]


def _generate_or_load_raw(system: System, params: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run FOM solver for all sampled trajectories, or load from .npz cache if available."""
    path, force_recompute = None, False

    if params["load"]["do_load"] is True:
        path = params["load"]["path"]
        force_recompute = params["force_recompute"]

    if path is not None and Path(path).is_file() and not force_recompute:
        with np.load(path, allow_pickle=False) as data:
            return data["u"], data["t"], data["params"], data["fom_times"]

    u0_batch = system.get_initial_condition()                       # (n_samples, nx)
    param_batch = np.asarray(system.get_params(), dtype=np.float64) # (n_samples,)
    n_samples = len(param_batch)

    trajectories = []
    fom_times = np.zeros(n_samples, dtype=np.float64)
    t_hist = None

    for i in range(n_samples):
        u_hist, t_curr, metrics = system.solve_exact(u0_batch[i], float(param_batch[i]))
        trajectories.append(u_hist)                                 # (nx, n_saved)
        fom_times[i] = float(metrics.get("Elapsed", 0.0))
        if t_hist is None:
            t_hist = np.asarray(t_curr, dtype=np.float64)

    u_all = np.stack(trajectories, axis=0)                          # (n_samples, nx, n_saved)

    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, u=u_all, t=t_hist, params=param_batch, fom_times=fom_times, x=system.x)

    return u_all, t_hist, param_batch, fom_times


def _build_split_dict(u: np.ndarray, params: np.ndarray, t: np.ndarray, fom_times: np.ndarray) -> dict:
    """Package one split for both ROMs and Neural Operators."""
    # Feature matrix (n_split * n_saved, 2) with rows [param, t] matching np.hstack(snapshots) order
    X_raw = np.array([[p, ti] for p in params for ti in t], dtype=np.float64) if len(params) > 0 else np.empty((0, 2))
    return {
        "u": u,                                                     # (n_split, nx, n_saved) float64
        "snapshots": [u[i] for i in range(len(u))],                 # list of (nx, n_saved) for ROM.fit()
        "params": params,                                           # (n_split,)
        "t": t,                                                     # (n_saved,)
        "fom_times": fom_times,                                     # (n_split,)
        "X_raw": X_raw,                                             # (n_split * n_saved, 2) for NIROM
    }


def _resolve_split_counts(n_total: int, params: dict) -> tuple[int, int, int]:
    """Compute (n_train, n_val, n_test) whole-trajectory split counts."""
    if all(k in params for k in ("n_train", "n_val", "n_test")):
        n_tr, n_va, n_te = int(params["n_train"]), int(params["n_val"]), int(params["n_test"])
        assert n_tr + n_va + n_te <= n_total, "Requested split counts exceed total generated samples."
        return n_tr, n_va, n_te

    r_tr, r_va, _ = params["split_ratios"]
    n_tr = max(1, int(round(n_total * r_tr)))
    n_va = max(0, int(round(n_total * r_va)))
    if n_tr + n_va > n_total:
        n_va = max(0, n_total - n_tr)
    n_te = max(0, n_total - n_tr - n_va)
    return n_tr, n_va, n_te


def get_data(system: System, params: dict | None = None) -> tuple[dict, dict, dict]:
    """
    Generate (or load) FOM trajectories for `system`,
    split by whole trajectory into (data_train, data_val, data_test),
    and attach PyTorch DataLoaders + s_out.
    """
    cfg = {} if params is None else params
    u_all, t, param_all, fom_times = _generate_or_load_raw(system, cfg)

    # Split sequentially by whole trajectory to prevent temporal leakage across splits
    n_tr, n_va, n_te = _resolve_split_counts(len(u_all), cfg)
    s_tr = slice(0, n_tr)
    s_va = slice(n_tr, n_tr + n_va)
    s_te = slice(n_tr + n_va, n_tr + n_va + n_te)

    train_t_final = cfg.get("train_t_final")
    if train_t_final is not None:
        t_mask = t <= float(train_t_final) + 1e-9
        data_train = _build_split_dict(u_all[s_tr][:, :, t_mask], param_all[s_tr], t[t_mask], fom_times[s_tr])
    else:
        data_train = _build_split_dict(u_all[s_tr], param_all[s_tr], t, fom_times[s_tr])
    data_val = _build_split_dict(u_all[s_va], param_all[s_va], t, fom_times[s_va])
    data_test = _build_split_dict(u_all[s_te], param_all[s_te], t, fom_times[s_te])

    # Build DataLoaders
    if cfg.get("build_loaders", True):
        stride = cfg["stride"]
        residual = cfg["residual"]
        batch_size = cfg["batch_size"]

        ds_train = StepDataset(data_train["u"], data_train["params"], stride=stride, residual=residual)
        s_out = ds_train.s_out
        data_train["dataset"] = ds_train
        data_train["loader"] = DataLoader(ds_train, batch_size=batch_size, shuffle=True)
        data_train["s_out"] = s_out

        for split in (data_val, data_test):
            if len(split["u"]) > 0:
                ds = StepDataset(split["u"], split["params"], stride=stride, residual=residual, s_out=s_out)
                split["dataset"] = ds
                split["loader"] = DataLoader(ds, batch_size=batch_size, shuffle=False)
            else:
                split["dataset"] = None
                split["loader"] = None
            split["s_out"] = s_out

    return data_train, data_val, data_test
