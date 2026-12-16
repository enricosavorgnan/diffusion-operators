"""Sample-Based Trajectory Conformal Prediction (Union of Balls) for PDE-Refiner."""
from __future__ import annotations

import math
import numpy as np
import torch


def conformal_quantile(scores: np.ndarray, alpha: float) -> tuple[float, int]:
    """
    Finite-sample split-conformal quantile:
        k = ceil((n_cal + 1) * (1 - alpha))
        q_hat = S_(k)  if k <= n_cal  else +inf.
    """
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    n_cal = len(scores)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    k = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    if k > n_cal or n_cal == 0:
        return float("inf"), k
    return float(scores[k - 1]), k


@torch.no_grad()
def sample_rollouts(model,
                    u_split: np.ndarray,
                    params_split: np.ndarray,
                    s_out: float,
                    residual: bool,
                    n_samples: int,
                    device: str | torch.device,
                    stride: int = 1,
                    batch_size: int = 64,
                    seed: int | None = None) -> np.ndarray:
    """
    Draw `n_samples` independent stochastic rollouts per trajectory in batch-parallel chunks.

    Args:
        u_split:      (N_traj, N_x, N_t_raw) array of FOM trajectories.
        params_split: (N_traj,) array of physical PDE parameters (e.g. nu).
    Returns:
        u_samples:    (N_traj, M, N_x, N_t) float64 array aligned with u_split[:, :, ::stride].
    """
    model.eval()
    u_sub = np.asarray(u_split[:, :, ::stride], dtype=np.float32)
    n_traj, nx, nt = u_sub.shape
    n_steps = nt - 1

    # Expand (N_traj, N_x) -> (N_traj * M, 1, N_x) so all M samples advance in parallel
    u0_all = np.repeat(u_sub[:, :, 0], n_samples, axis=0)
    cond_all = np.repeat(np.asarray(params_split, dtype=np.float32).reshape(-1, 1), n_samples, axis=0)
    total = n_traj * n_samples
    out = np.empty((total, nx, nt), dtype=np.float64)

    dev = torch.device(device)
    rng_devices = [dev.index if dev.index is not None else 0] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=rng_devices):
        if seed is not None:
            torch.manual_seed(int(seed))
        for start in range(0, total, max(1, int(batch_size))):
            end = min(start + max(1, int(batch_size)), total)
            u_curr = torch.from_numpy(u0_all[start:end]).to(dev).unsqueeze(1)   # (B, 1, N_x)
            cond_b = torch.from_numpy(cond_all[start:end]).to(dev)              # (B, 1)

            out[start:end, :, 0] = u_curr[:, 0, :].cpu().numpy()
            for step in range(n_steps):
                pred = model.predict_step(u_curr, cond_b)
                u_curr = u_curr + s_out * pred if residual else pred
                out[start:end, :, step + 1] = u_curr[:, 0, :].cpu().numpy()

    return out.reshape(n_traj, n_samples, nx, nt)


def compute_pointwise_scores(u_true: np.ndarray,
                             u_samples: np.ndarray,
                             eps: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Time-adaptive pointwise space-time Sample-Based nonconformity scores using spatial-RMS
    per-step normalization (eliminates single-node near-zero denominator spikes while
    preserving exact simultaneous space-time coverage >= 1 - alpha):
        d_pt(i, x, t)     = min_{j=1..M} |u_i(x, t) - u_hat_i^(j)(x, t)|
        sigma_rms(i, t)   = sqrt(mean_x Var_{j=1..M}(u_hat_i^(j)(x, t)))
        S_i^pt            = max_{t=1..H, x} d_pt(i, x, t) / (sigma_rms(i, t) + eps).

    Args:
        u_true:    (N_traj, N_x, N_t)
        u_samples: (N_traj, M, N_x, N_t)
    Returns:
        scores (N_traj,), sigma_pt (N_traj, N_x, N_t), min_err_pt (N_traj, N_x, N_t).
    """
    u_true = np.asarray(u_true, dtype=np.float64)
    u_samples = np.asarray(u_samples, dtype=np.float64)
    var_node = np.var(u_samples, axis=1)                                        # (N_traj, N_x, N_t)
    sigma_rms = np.sqrt(np.mean(var_node, axis=1, keepdims=True))               # (N_traj, 1, N_t)
    sigma_pt = np.broadcast_to(sigma_rms, u_true.shape).copy()                  # (N_traj, N_x, N_t)
    min_err_pt = np.min(np.abs(u_samples - u_true[:, None, :, :]), axis=1)      # (N_traj, N_x, N_t)

    # Exclude t = 0 (exact IC where error = 0 and spread = 0)
    ratio = min_err_pt[:, :, 1:] / (sigma_pt[:, :, 1:] + float(eps))
    scores = np.max(ratio, axis=(1, 2))                                         # (N_traj,)
    return scores, sigma_pt, min_err_pt


def _spatial_norm(arr: np.ndarray, M=None) -> np.ndarray:
    """Compute spatial M-norm (or Euclidean L2 if M is None) along axis -2 of (..., N_x, N_t)."""
    if M is None:
        return np.linalg.norm(arr, axis=-2)
    orig_shape = arr.shape
    nx, nt = orig_shape[-2], orig_shape[-1]
    flat = arr.reshape(-1, nx, nt)
    # Handle sparse or dense mass matrix M of shape (N_x, N_x)
    m_flat = np.empty_like(flat)
    for idx in range(flat.shape[0]):
        m_flat[idx] = M @ flat[idx]
    val = np.sqrt(np.maximum(np.sum(flat * m_flat, axis=1), 0.0))
    return val.reshape(*orig_shape[:-2], nt)


def compute_functional_scores(u_true: np.ndarray,
                              u_samples: np.ndarray,
                              M=None,
                              eps: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Time-adaptive functional (M-norm / L2) Sample-Based trajectory scores:
        d_fn(i, t)     = min_{j=1..M} ||u_i(., t) - u_hat_i^(j)(., t)||_M
        sigma_fn(i, t) = sqrt(mean_j ||u_hat_i^(j)(., t) - u_bar_i(., t)||_M^2)
        S_i^fn         = max_{t=1..H} d_fn(i, t) / (sigma_fn(i, t) + eps).

    Returns:
        scores (N_traj,), sigma_fn (N_traj, N_t), min_err_fn (N_traj, N_t).
    """
    u_true = np.asarray(u_true, dtype=np.float64)
    u_samples = np.asarray(u_samples, dtype=np.float64)
    u_mean = np.mean(u_samples, axis=1, keepdims=True)                          # (N_traj, 1, N_x, N_t)

    sample_dev = _spatial_norm(u_samples - u_mean, M=M)                         # (N_traj, M, N_t)
    sigma_fn = np.sqrt(np.mean(sample_dev ** 2, axis=1))                        # (N_traj, N_t)

    sample_err = _spatial_norm(u_samples - u_true[:, None, :, :], M=M)          # (N_traj, M, N_t)
    min_err_fn = np.min(sample_err, axis=1)                                     # (N_traj, N_t)

    ratio = min_err_fn[:, 1:] / (sigma_fn[:, 1:] + float(eps))
    scores = np.max(ratio, axis=1)                                              # (N_traj,)
    return scores, sigma_fn, min_err_fn


def cross_swap_coverage(cal_scores: np.ndarray,
                        test_scores: np.ndarray,
                        alpha: float,
                        n_swaps: int = 100,
                        seed: int = 42) -> tuple[float, float]:
    """
    Evaluate empirical coverage mean +/- std across `n_swaps` random (n_cal, n_test)
    re-splits of the pooled unseen trajectories (zero extra model evaluations).
    """
    pooled = np.concatenate([np.asarray(cal_scores, dtype=np.float64),
                             np.asarray(test_scores, dtype=np.float64)])
    n_cal = len(cal_scores)
    rng = np.random.default_rng(seed)
    covs = np.empty(n_swaps, dtype=np.float64)
    for s in range(n_swaps):
        perm = rng.permutation(len(pooled))
        q_hat, _ = conformal_quantile(pooled[perm[:n_cal]], alpha)
        covs[s] = float(np.mean(pooled[perm[n_cal:]] <= q_hat))
    return float(np.mean(covs)), float(np.std(covs))


def compute_decorrelation_times(u_true: np.ndarray,
                                u_samples: np.ndarray,
                                t: np.ndarray,
                                thresh: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute per-trajectory pairwise sample cross-correlation drop time vs. ground-truth
    correlation drop time (Lippe et al., §4.1 Fig. 6) for UQ calibration scatter plots.
    """
    n_traj, m_ens, _, nt = u_samples.shape
    t = np.asarray(t, dtype=np.float64)
    uq_times = np.full(n_traj, float(t[-1]), dtype=np.float64)
    true_times = np.full(n_traj, float(t[-1]), dtype=np.float64)

    for i in range(n_traj):
        ut = u_true[i]                                                          # (N_x, N_t)
        ut_c = ut - ut.mean(axis=0, keepdims=True)
        ut_n = np.linalg.norm(ut_c, axis=0) + 1e-15

        us = u_samples[i]                                                       # (M, N_x, N_t)
        us_c = us - us.mean(axis=1, keepdims=True)
        us_n = np.linalg.norm(us_c, axis=1) + 1e-15                             # (M, N_t)

        # Mean sample-to-FOM spatial Pearson r(t)
        r_true = np.mean(np.sum(us_c * ut_c[None, :, :], axis=1) / (us_n * ut_n[None, :]), axis=0)
        below_true = np.where(r_true < thresh)[0]
        if len(below_true) > 0:
            true_times[i] = float(t[below_true[0]])

        # Mean pairwise spatial Pearson r(t) across all distinct sample pairs (j < l)
        if m_ens > 1:
            unit = us_c / us_n[:, None, :]                                      # (M, N_x, N_t)
            sum_vec = np.sum(unit, axis=0)                                      # (N_x, N_t)
            sum_all = np.sum(sum_vec ** 2, axis=0)                              # (N_t,)
            r_pair = (sum_all - m_ens) / (m_ens * (m_ens - 1))
            below_pair = np.where(r_pair < thresh)[0]
            if len(below_pair) > 0:
                uq_times[i] = float(t[below_pair[0]])

    return uq_times, true_times


def _calibrate_family(cal_scores: np.ndarray,
                      test_scores: np.ndarray,
                      sigma_test: np.ndarray,
                      alphas: list[float],
                      eps: float,
                      n_swaps: int,
                      seed: int) -> dict:
    """Calibrate quantiles, time-adaptive radii, empirical coverage, and cross-swap stats."""
    levels = {}
    for alpha in alphas:
        q_hat, k_idx = conformal_quantile(cal_scores, alpha)
        radii = np.zeros_like(sigma_test, dtype=np.float64)
        if np.isfinite(q_hat):
            radii[..., 1:] = q_hat * (sigma_test[..., 1:] + float(eps))
        else:
            radii[..., 1:] = np.inf

        cov = float(np.mean(test_scores <= q_hat))
        swap_mean, swap_std = cross_swap_coverage(cal_scores, test_scores, alpha, n_swaps=n_swaps, seed=seed)
        mean_rad = float(np.mean(radii[..., 1:])) if np.isfinite(q_hat) else float("inf")

        levels[float(alpha)] = {
            "alpha": float(alpha),
            "target_coverage": round(1.0 - float(alpha), 4),
            "k_idx": int(k_idx),
            "q_hat": float(q_hat),
            "empirical_coverage": cov,
            "swap_coverage_mean": swap_mean,
            "swap_coverage_std": swap_std,
            "mean_radius": mean_rad,
            "radii_test": radii,
        }
    return levels


def run_sample_conformal(model,
                         system,
                         data_cal: dict,
                         data_test: dict,
                         data_params: dict,
                         verify_params: dict,
                         s_out: float,
                         device: str | torch.device) -> dict:
    """
    End-to-end Sample-Based Trajectory Conformal Prediction (Union of Balls) pipeline:
      1. Draws M independent stochastic PDE-Refiner rollouts on data_cal (validation) & data_test.
      2. Computes time-adaptive pointwise & functional (M-norm / L2) nearest-sample scores.
      3. Calibrates finite-sample quantiles for all requested alphas (default: [0.10, 0.05] -> 90%, 95%).
      4. Audits empirical simultaneous coverage, cross-swap stability, sharpness, and decorrelation UQ.
    """
    if not getattr(model, "is_refiner", False):
        raise ValueError("Sample-based conformal prediction ('ball') requires a PDERefiner model (model.refine: true).")

    stride = int(data_params.get("stride", 1))
    residual = bool(data_params.get("residual", True))
    alphas = [float(a) for a in verify_params.get("alphas", [0.10, 0.05])]
    n_samples = int(verify_params.get("n_samples", 16))
    eps = float(verify_params.get("eps", 1e-4))
    batch_size = int(verify_params.get("batch_size", 64))
    n_swaps = int(verify_params.get("n_swaps", 100))
    seed = int(verify_params.get("seed", 42))

    u_cal_true = np.asarray(data_cal["u"][:, :, ::stride], dtype=np.float64)
    u_test_true = np.asarray(data_test["u"][:, :, ::stride], dtype=np.float64)
    t = np.asarray(data_test["t"][::stride], dtype=np.float64)
    M_mat = getattr(system, "M", None)

    n_cal, n_test = len(u_cal_true), len(u_test_true)

    # Stage 1: Stochastic Refiner rollouts on calibration (val) and test sets
    u_cal_samples = sample_rollouts(
        model, data_cal["u"], data_cal["params"],
        s_out=s_out, residual=residual, n_samples=n_samples,
        device=device, stride=stride, batch_size=batch_size, seed=seed,
    )
    u_test_samples = sample_rollouts(
        model, data_test["u"], data_test["params"],
        s_out=s_out, residual=residual, n_samples=n_samples,
        device=device, stride=stride, batch_size=batch_size, seed=seed + 1,
    )

    # Stage 2 & 3: Pointwise (for certified 02-style snapshot ribbons) + Functional M-norm (for tube plot)
    cal_pt_scores, _, _ = compute_pointwise_scores(u_cal_true, u_cal_samples, eps=eps)
    test_pt_scores, test_pt_sigma, test_pt_err = compute_pointwise_scores(u_test_true, u_test_samples, eps=eps)
    pt_levels = _calibrate_family(cal_pt_scores, test_pt_scores, test_pt_sigma, alphas, eps, n_swaps, seed)

    cal_fn_scores, _, _ = compute_functional_scores(u_cal_true, u_cal_samples, M=M_mat, eps=eps)
    test_fn_scores, test_fn_sigma, test_fn_err = compute_functional_scores(u_test_true, u_test_samples, M=M_mat, eps=eps)
    fn_levels = _calibrate_family(cal_fn_scores, test_fn_scores, test_fn_sigma, alphas, eps, n_swaps, seed)

    # Bonus: Lippe et al. ensemble decorrelation times for plot_12_uq_calibration
    uq_times, true_times = compute_decorrelation_times(u_test_true, u_test_samples, t, thresh=0.8)

    summary = {
        "method": "sample_conformal_ball",
        "n_cal": n_cal,
        "n_test": n_test,
        "n_samples": n_samples,
        "eps": eps,
        "pointwise": {
            f"{int(round((1.0 - a) * 100))}%": {
                k: v for k, v in lv.items() if k != "radii_test"
            }
            for a, lv in pt_levels.items()
        },
        "functional": {
            f"{int(round((1.0 - a) * 100))}%": {
                k: v for k, v in lv.items() if k != "radii_test"
            }
            for a, lv in fn_levels.items()
        },
    }

    return {
        "alphas": alphas,
        "n_cal": n_cal,
        "n_test": n_test,
        "n_samples": n_samples,
        "eps": eps,
        "t": t,
        "u_test_true": u_test_true,
        "u_test_samples": u_test_samples,
        "u_test_mean": np.mean(u_test_samples, axis=1),
        "u_test_std": np.std(u_test_samples, axis=1),
        "pointwise": {
            "levels": pt_levels,
            "sigma_test": test_pt_sigma,
            "min_err_test": test_pt_err,
            "cal_scores": cal_pt_scores,
            "test_scores": test_pt_scores,
        },
        "functional": {
            "levels": fn_levels,
            "sigma_test": test_fn_sigma,
            "min_err_test": test_fn_err,
            "cal_scores": cal_fn_scores,
            "test_scores": test_fn_scores,
        },
        "uq_times": uq_times,
        "true_times": true_times,
        "summary": summary,
    }
