"""Compact, publication-grade visualization suite (14 numbered plots, single & multi-model, 240 dpi)."""
from pathlib import Path
import numpy as np
from matplotlib.colors import to_rgb
import matplotlib.pyplot as plt

DPI = 240
CMAP = "inferno"
PALETTE = {
    "blue": "#2B5B84",
    "amber": "#D9822B",
    "coral": "#C84B31",
    "sage": "#3B7A57",
    "charcoal": "#2A2A2A",
    "grid": "#D8D8D8",
}
_CYCLE = [
    PALETTE["blue"],
    PALETTE["coral"],
    PALETTE["sage"],
    PALETTE["amber"],
    "#6B4C9A",
    "#1F8A9C",
    "#C23B75",
    "#7A8B2E",
    "#8C564B",
    "#E05A8D",
    "#5A6B7C",
    "#B59410",
]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.edgecolor": PALETTE["charcoal"], "axes.linewidth": 0.9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": PALETTE["grid"], "grid.linestyle": "--", "grid.alpha": 0.65,
    "lines.linewidth": 1.6,
})


def _save(fig, out_dir: Path, fname: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / fname
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _as_dict(u_pred) -> dict[str, np.ndarray]:
    """Normalize single array or {name: array} dict into a uniform multi-model mapping."""
    return u_pred if isinstance(u_pred, dict) else {"Pred": u_pred}


def _model_colors(n: int) -> list:
    if n <= len(_CYCLE):
        return _CYCLE[:n]
    return [plt.cm.tab20(i % 20) for i in range(n)]


def _pearson_curve(u_true: np.ndarray, u_pred: np.ndarray) -> np.ndarray:
    """Spatial Pearson correlation r(t) for (nx, nt) trajectories."""
    a = u_true - u_true.mean(axis=0, keepdims=True)
    b = u_pred - u_pred.mean(axis=0, keepdims=True)
    den = np.sqrt(np.sum(a ** 2, axis=0) * np.sum(b ** 2, axis=0)) + 1e-15
    return np.sum(a * b, axis=0) / den


def plot_01_spacetime(out_dir: Path, x, t, u_true, u_pred) -> list[Path]:
    """01: Space-time (x, t) heatmaps of FOM, prediction, and absolute error (single model)."""
    err = np.abs(u_pred - u_true)
    vmin, vmax = float(min(u_true.min(), u_pred.min())), float(max(u_true.max(), u_pred.max()))
    extent = [float(t[0]), float(t[-1]), float(x[0]), float(x[-1])]
    specs = [
        (u_true, "Ground Truth", vmin, vmax, "01a_spacetime_ground_truth.png"),
        (u_pred, "Prediction", vmin, vmax, "01b_spacetime_prediction.png"),
        (err, "Abs Error", 0.0, float(err.max()) + 1e-12, "01c_spacetime_abs_error.png"),
    ]

    def _draw(fig, ax, arr, title, lo, hi, ylabel=False):
        im = ax.imshow(arr, origin="lower", aspect="auto", extent=extent, cmap=CMAP, vmin=lo, vmax=hi)
        ax.set(title=title, xlabel="t")
        if ylabel:
            ax.set_ylabel("x")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), sharey=True, constrained_layout=True)
    for i, (ax, (arr, title, lo, hi, _)) in enumerate(zip(axes, specs)):
        _draw(fig, ax, arr, title, lo, hi, ylabel=(i == 0))
    saved = [_save(fig, out_dir, "01_spacetime.png")]

    for arr, title, lo, hi, fname in specs:
        fig_s, ax_s = plt.subplots(figsize=(4.8, 3.6), constrained_layout=True)
        _draw(fig_s, ax_s, arr, title, lo, hi, ylabel=True)
        saved.append(_save(fig_s, out_dir, fname))
    return saved


def plot_02_snapshots(out_dir: Path, x, t, u_true, u_pred, n_slices: int = 5) -> list[Path]:
    """02: Spatial profiles u(x, t_i) across time slices (single or multi-model), combined + per-slice."""
    preds = _as_dict(u_pred)
    idxs = np.unique(np.linspace(0, len(t) - 1, n_slices, dtype=int))
    saved = []

    if len(preds) == 1 and not isinstance(u_pred, dict):
        pred = next(iter(preds.values()))
        fig, ax = plt.subplots(figsize=(7.5, 3.8), constrained_layout=True)
        for idx, col in zip(idxs, plt.cm.Blues(np.linspace(0.35, 0.95, len(idxs)))):
            ax.plot(x, pred[:, idx], color=col, ls="-", lw=1.8, label=f"t={t[idx]:.2f}")
            ax.plot(x, u_true[:, idx], color=col, ls="--", lw=1.4, zorder=5)
        ax.plot([], [], color=PALETTE["charcoal"], ls="--", lw=1.4, label="FOM")
        ax.plot([], [], color=PALETTE["charcoal"], ls="-", lw=1.8, label="Pred")
        ax.set(title="Spatial Snapshots", xlabel="x", ylabel="u(x, t)")
        ax.legend(frameon=False, ncol=3, fontsize=8)
        saved.append(_save(fig, out_dir, "02_snapshots.png"))

        pred_col = _model_colors(1)[0]
        for i, idx in enumerate(idxs):
            fig_s, ax_s = plt.subplots(figsize=(6.8, 3.6), constrained_layout=True)
            ax_s.plot(x, u_true[:, idx], color=PALETTE["charcoal"], ls="--", lw=1.6, zorder=5, label="FOM")
            ax_s.plot(x, pred[:, idx], color=pred_col, ls="-", lw=1.8, label="Pred")
            ax_s.set(title=f"Spatial Snapshot (t={t[idx]:.2f})", xlabel="x", ylabel="u(x, t)")
            ax_s.legend(frameon=False, fontsize=8.5)
            saved.append(_save(fig_s, out_dir, f"02{chr(ord('a') + i)}_snapshots_t{i}.png"))
    else:
        colors = _model_colors(len(preds))

        def _draw_multi_slice(ax, idx):
            ax.plot(x, u_true[:, idx], color=PALETTE["charcoal"], ls="--", lw=1.8, zorder=5, label="FOM")
            for (name, arr), col in zip(preds.items(), colors):
                ax.plot(x, arr[:, idx], color=col, ls="-", lw=1.5, label=name)

        n_panels = len(idxs)
        fig, axes = plt.subplots(1, n_panels, figsize=(3.4 * n_panels, 3.6), sharey=True, constrained_layout=True)
        axes = np.atleast_1d(axes)
        for i, (ax, idx) in enumerate(zip(axes, idxs)):
            _draw_multi_slice(ax, idx)
            ax.set(title=f"t={t[idx]:.2f}", xlabel="x")
            if i == 0:
                ax.set_ylabel("u(x, t)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=min(len(labels), 4), frameon=False, fontsize=8.5)
        saved.append(_save(fig, out_dir, "02_snapshots.png"))

        for i, idx in enumerate(idxs):
            fig_s, ax_s = plt.subplots(figsize=(7.5, 3.8), constrained_layout=True)
            _draw_multi_slice(ax_s, idx)
            ax_s.set(title=f"Spatial Snapshot (t={t[idx]:.2f})", xlabel="x", ylabel="u(x, t)")
            ax_s.legend(frameon=False, ncol=min(len(preds) + 1, 3), fontsize=8)
            saved.append(_save(fig_s, out_dir, f"02{chr(ord('a') + i)}_snapshots_t{i}.png"))

    return saved


def plot_03_rollout_error(out_dir: Path, t, u_true, u_pred, M=None):
    """03: Log-scale relative M/L2 error growth over t (single or multi-model)."""
    preds = _as_dict(u_pred)
    den = (np.sqrt(np.maximum(np.sum(u_true * (M @ u_true), axis=0), 0.0)) if M is not None else np.linalg.norm(u_true, axis=0)) + 1e-15
    ylabel = "Rel M-Error" if M is not None else "Rel L2 Error"
    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    for (name, arr), col in zip(preds.items(), _model_colors(len(preds))):
        diff = arr - u_true
        num = np.sqrt(np.maximum(np.sum(diff * (M @ diff), axis=0), 0.0)) if M is not None else np.linalg.norm(diff, axis=0)
        ax.semilogy(t, np.maximum(num / den, 1e-16), color=col, label=name)
    ax.set(title="Rollout Error", xlabel="t", ylabel=ylabel)
    if len(preds) > 1:
        ax.legend(frameon=False, fontsize=8.5)
    return _save(fig, out_dir, "03_rollout_error.png")


def plot_04_correlation(out_dir: Path, t, u_true, u_pred):
    """04: Spatial Pearson correlation r(t) with 0.9 / 0.8 thresholds (single or multi-model)."""
    preds = _as_dict(u_pred)
    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    for thr in (0.9, 0.8):
        ax.axhline(thr, color=PALETTE["charcoal"], ls=":", lw=0.9, alpha=0.6)
    for (name, arr), col in zip(preds.items(), _model_colors(len(preds))):
        r = _pearson_curve(u_true, arr)
        ax.plot(t, r, color=col, label=name)
        if len(preds) == 1:
            for thr, lcol in [(0.9, PALETTE["sage"]), (0.8, PALETTE["coral"])]:
                below = np.where(r < thr)[0]
                if len(below) > 0:
                    t_hit = float(t[below[0]])
                    ax.axvline(t_hit, color=lcol, ls="--", lw=1.1, label=f"r<{thr}: {t_hit:.2f}")
    ax.set(title="Rollout Correlation", xlabel="t", ylabel="Pearson r", ylim=(-0.05, 1.05))
    ax.legend(frameon=False, fontsize=8.5)
    return _save(fig, out_dir, "04_correlation.png")


def plot_05_invariants(out_dir: Path, t, u_true, u_pred, M=None, dx: float = 1.0) -> list[Path]:
    """05: Energy E(t) and momentum P(t) conservation (single or multi-model), combined + split."""
    preds = _as_dict(u_pred)
    colors = _model_colors(len(preds))
    e_true = 0.5 * (np.sum(u_true * (M @ u_true), axis=0) if M is not None else dx * np.sum(u_true ** 2, axis=0))
    p_true = dx * np.sum(u_true, axis=0)
    e_preds, p_preds = [], []
    for (name, arr), col in zip(preds.items(), colors):
        e_p = 0.5 * (np.sum(arr * (M @ arr), axis=0) if M is not None else dx * np.sum(arr ** 2, axis=0))
        e_preds.append((name, e_p, col))
        p_preds.append((name, dx * np.sum(arr, axis=0), col))

    def _draw(ax, y_true, y_preds, title, ylabel, show_legend=True):
        ax.plot(t, y_true, color=PALETTE["charcoal"], ls="--", lw=1.8, zorder=5, label="FOM")
        for name, y_p, col in y_preds:
            ax.plot(t, y_p, color=col, ls="-", label=name)
        ax.set(title=title, xlabel="t", ylabel=ylabel)
        if show_legend:
            ax.legend(frameon=False, fontsize=8)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.5), constrained_layout=True)
    _draw(ax1, e_true, e_preds, "Energy E(t)", "E", show_legend=True)
    _draw(ax2, p_true, p_preds, "Momentum P(t)", "P", show_legend=False)
    saved = [_save(fig, out_dir, "05_invariants.png")]

    for y_true, y_preds, title, ylabel, fname in [
        (e_true, e_preds, "Energy E(t)", "E", "05a_invariants_energy.png"),
        (p_true, p_preds, "Momentum P(t)", "P", "05b_invariants_momentum.png"),
    ]:
        fig_s, ax_s = plt.subplots(figsize=(6.0, 3.6), constrained_layout=True)
        _draw(ax_s, y_true, y_preds, title, ylabel, show_legend=True)
        saved.append(_save(fig_s, out_dir, fname))
    return saved


def plot_06_spectrum(out_dir: Path, u_true, u_pred) -> list[Path]:
    """06: Spatial power spectrum |FFT(u)| and relative spectral error (single or multi-model), combined + split."""
    preds = _as_dict(u_pred)
    colors = _model_colors(len(preds))
    nx = u_true.shape[0]
    ks = np.arange(nx // 2 + 1)
    ft_true = np.abs(np.fft.rfft(u_true, axis=0) / nx).mean(axis=1)
    ft_preds, ft_errs = [], []
    for (name, arr), col in zip(preds.items(), colors):
        ft_p = np.abs(np.fft.rfft(arr, axis=0) / nx).mean(axis=1)
        ft_e = np.abs(np.fft.rfft(arr - u_true, axis=0) / nx).mean(axis=1)
        ft_preds.append((name, ft_p, col))
        ft_errs.append((name, ft_e / (ft_true + 1e-12), col))

    def _draw_power(ax):
        ax.semilogy(ks, ft_true + 1e-16, color=PALETTE["charcoal"], ls="--", lw=1.8, zorder=5, label="FOM")
        for name, ft_p, col in ft_preds:
            ax.semilogy(ks, ft_p + 1e-16, color=col, ls="-", label=name)
        ax.set(title="Power Spectrum", xlabel="Wavenumber k", ylabel="Amplitude")
        ax.legend(frameon=False, fontsize=8)

    def _draw_error(ax, show_legend=False):
        for name, rel_e, col in ft_errs:
            ax.semilogy(ks, rel_e + 1e-16, color=col, ls="-", label=name)
        ax.set(title="Relative Spectral Error", xlabel="Wavenumber k", ylabel="Rel Error")
        if show_legend:
            ax.legend(frameon=False, fontsize=8)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), constrained_layout=True)
    _draw_power(ax1)
    _draw_error(ax2, show_legend=False)
    saved = [_save(fig, out_dir, "06_spectrum.png")]

    fig_a, ax_a = plt.subplots(figsize=(6.0, 3.6), constrained_layout=True)
    _draw_power(ax_a)
    saved.append(_save(fig_a, out_dir, "06a_spectrum_power.png"))

    fig_b, ax_b = plt.subplots(figsize=(6.0, 3.6), constrained_layout=True)
    _draw_error(ax_b, show_legend=len(preds) > 1)
    saved.append(_save(fig_b, out_dir, "06b_spectrum_error.png"))
    return saved


def plot_07_refiner_steps(out_dir: Path, u_true_step, step_preds: list[np.ndarray], sigmas: np.ndarray) -> list[Path]:
    """07: PDE-Refiner spectrum |FFT(pred_k)|, spectral error per step k = 0..K, and noise schedule."""
    nx = u_true_step.shape[0]
    ks = np.arange(nx // 2 + 1)
    colors = plt.cm.Blues(np.linspace(0.35, 0.95, len(step_preds)))
    ft_true = np.abs(np.fft.rfft(u_true_step) / nx)
    ft_preds = [np.abs(np.fft.rfft(pred_k) / nx) for pred_k in step_preds]
    ft_errs = [np.abs(np.fft.rfft(pred_k - u_true_step) / nx) for pred_k in step_preds]

    def _draw_spec(ax):
        ax.semilogy(ks, ft_true + 1e-16, color=PALETTE["charcoal"], ls="--", lw=1.8, zorder=5, label="FOM")
        for k, (ft_k, col) in enumerate(zip(ft_preds, colors)):
            ax.semilogy(ks, ft_k + 1e-16, color=col, ls="-", label=f"k={k}")
        ax.set(title="Refiner Spectrum", xlabel="Wavenumber k", ylabel="Amplitude")
        ax.legend(frameon=False, fontsize=8)

    def _draw_err(ax):
        for k, (err_k, col) in enumerate(zip(ft_errs, colors)):
            ax.semilogy(ks, err_k + 1e-16, color=col, ls="-", label=f"k={k}")
        ax.set(title="Refiner Spectral Error", xlabel="Wavenumber k", ylabel="|FFT(err)|")
        ax.legend(frameon=False, fontsize=8)

    def _draw_sched(ax):
        ax.semilogy(np.arange(len(sigmas)), np.maximum(sigmas, 1e-16), "o-", color=PALETTE["blue"])
        ax.set(title="Refiner Noise Schedule", xlabel="Step k", ylabel="sigma_k")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 3.6), constrained_layout=True)
    _draw_spec(ax1)
    _draw_err(ax2)
    _draw_sched(ax3)
    saved = [_save(fig, out_dir, "07_refiner_steps.png")]

    for draw_fn, fname in [
        (_draw_spec, "07a_refiner_spectrum.png"),
        (_draw_err, "07b_refiner_spectral_error.png"),
        (_draw_sched, "07c_refiner_noise_schedule.png"),
    ]:
        fig_s, ax_s = plt.subplots(figsize=(6.0, 3.6), constrained_layout=True)
        draw_fn(ax_s)
        saved.append(_save(fig_s, out_dir, fname))
    return saved


def plot_08_operator_diag(out_dir: Path, model, x=None):
    """08: FNO spectral filter norms ||R_l(k)||_F or DeepONet learned trunk modes."""
    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    if hasattr(model, "convs") and len(model.convs) > 0 and hasattr(model.convs[0], "weights_re"):
        colors = plt.cm.Blues(np.linspace(0.4, 0.95, len(model.convs)))
        for idx, (conv, col) in enumerate(zip(model.convs, colors)):
            re, im = conv.weights_re.detach().cpu().numpy(), conv.weights_im.detach().cpu().numpy()
            norms = np.sqrt(np.sum(re ** 2 + im ** 2, axis=(0, 1)))
            ax.plot(np.arange(len(norms)), norms, "o-", ms=3, color=col, label=f"L{idx + 1}")
        ax.set(title="FNO Spectral Weights", xlabel="Mode k", ylabel="||R(k)||_F")
        ax.legend(frameon=False, ncol=2, fontsize=8)
    elif hasattr(model, "trunk") and hasattr(model, "_encode_coords"):
        import torch
        psi = model.default_psi if x is None else torch.as_tensor(x, dtype=torch.float32, device=model.bias.device)
        with torch.no_grad():
            modes = model.trunk(model._encode_coords(psi)).cpu().numpy()
        psi_np = psi.detach().cpu().numpy()
        for j, col in enumerate(plt.cm.Blues(np.linspace(0.4, 0.95, min(4, modes.shape[1])))):
            ax.plot(psi_np, modes[:, j], color=col, label=f"t_{j + 1}")
        ax.set(title="DeepONet Trunk Modes", xlabel="x", ylabel="t_k(x)")
        ax.legend(frameon=False, ncol=2, fontsize=8)
    else:
        plt.close(fig)
        return None
    return _save(fig, out_dir, "08_operator_diag.png")


def plot_09_losses(out_dir: Path, train_metrics: dict):
    """09: Per-step training loss and step-based validation loss with best_step."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
    tr_steps = train_metrics.get("train_loss_steps") or train_metrics.get("Losses")
    if tr_steps is not None:
        ax.semilogy(np.arange(1, len(tr_steps) + 1), np.maximum(tr_steps, 1e-16), color=PALETTE["blue"], alpha=0.65, label="Train")
    eval_steps, val_hist = train_metrics.get("eval_steps", []), train_metrics.get("val_history", [])
    if eval_steps and val_hist:
        val_losses = [v["loss"] for v in val_hist]
        ax.semilogy(eval_steps, np.maximum(val_losses, 1e-16), "o-", ms=3.5, color=PALETTE["coral"], label="Val")
        if train_metrics.get("best_step") is not None:
            ax.axvline(train_metrics["best_step"], color=PALETTE["sage"], ls="--", lw=1.1, label="Best")
    ax.set(title="Training & Val Loss", xlabel="Step", ylabel="Loss")
    ax.legend(frameon=False, fontsize=8.5)
    return _save(fig, out_dir, "09_losses.png")


def plot_10_pod_spectrum(out_dir: Path, eigenvals: np.ndarray, n_modes: int):
    """10: POD normalized eigenvalue decay and unresolved energy fraction."""
    ev = np.maximum(eigenvals, 0.0)
    k_max = min(len(ev), max(50, n_modes + 10))
    ks = np.arange(1, k_max + 1)
    cum_res = np.maximum(1.0 - np.cumsum(ev[:k_max]) / (np.sum(ev) + 1e-15), 1e-16)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.5), constrained_layout=True)
    ax1.semilogy(ks, ev[:k_max] / (ev[0] + 1e-15) + 1e-16, "o-", ms=3, color=PALETTE["blue"])
    ax1.axvline(n_modes, color=PALETTE["coral"], ls="--", label=f"N={n_modes}")
    ax1.set(title="POD Eigenvalues", xlabel="Mode j", ylabel="lambda_j / lambda_1")
    ax1.legend(frameon=False, fontsize=8.5)
    ax2.semilogy(ks, cum_res, "s-", ms=3, color=PALETTE["blue"])
    ax2.axvline(n_modes, color=PALETTE["coral"], ls="--")
    ax2.set(title="Unresolved Energy", xlabel="Modes N", ylabel="1 - Energy")
    return _save(fig, out_dir, "10_pod_spectrum.png")


def plot_11_deim_error(out_dir: Path, x, u_ref_slice, p_idx=None, error_dict: dict | None = None):
    """11: DEIM collocation nodes and projection vs ROM/DEIM error bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.5), constrained_layout=True)
    ax1.plot(x, u_ref_slice, color=PALETTE["charcoal"], alpha=0.65, label="Field")
    if p_idx is not None:
        ax1.scatter(x[p_idx], u_ref_slice[p_idx], color=PALETTE["coral"], s=22, zorder=5, label=f"DEIM ({len(p_idx)})")
    ax1.set(title="DEIM Nodes", xlabel="x", ylabel="u")
    ax1.legend(frameon=False, fontsize=8.5)
    if error_dict:
        names, vals = list(error_dict.keys()), [max(float(v), 1e-16) for v in error_dict.values()]
        ax2.bar(names, vals, color=plt.cm.Blues(np.linspace(0.45, 0.85, len(names))))
        ax2.set_yscale("log")
        ax2.set(title="Error Breakdown", ylabel="Rel Error")
    return _save(fig, out_dir, "11_deim_error.png")


def plot_12_uq_calibration(out_dir: Path, x, u_true_slice, u_mean_slice, u_std_slice, uq_times=None, true_times=None):
    """12: Spatial mean +/- 2*sigma band and UQ calibration scatter (R^2)."""
    n_cols = 2 if (uq_times is not None and true_times is not None) else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(5.5 * n_cols, 3.6), constrained_layout=True)
    ax1 = axes[0] if n_cols == 2 else axes
    ax1.plot(x, u_true_slice, color=PALETTE["charcoal"], label="FOM")
    ax1.plot(x, u_mean_slice, "--", color=PALETTE["blue"], label="Mean")
    ax1.fill_between(x, u_mean_slice - 2.0 * u_std_slice, u_mean_slice + 2.0 * u_std_slice, color=PALETTE["blue"], alpha=0.22, label="±2σ")
    ax1.set(title="Prediction ± 2σ", xlabel="x", ylabel="u")
    ax1.legend(frameon=False, fontsize=8.5)
    if n_cols == 2:
        ut, tt = np.asarray(uq_times, dtype=float), np.asarray(true_times, dtype=float)
        coef = np.polyfit(ut, tt, 1) if len(ut) > 1 else [1.0, 0.0]
        fit = np.polyval(coef, ut)
        r2 = 1.0 - np.sum((tt - fit) ** 2) / (np.sum((tt - tt.mean()) ** 2) + 1e-15)
        axes[1].scatter(ut, tt, color=PALETTE["blue"], s=24, alpha=0.8)
        axes[1].plot(np.sort(ut), np.polyval(coef, np.sort(ut)), "--", color=PALETTE["coral"], label=f"R²={r2:.2f}")
        axes[1].set(title="UQ Calibration", xlabel="Ensemble Time", ylabel="True Time")
        axes[1].legend(frameon=False, fontsize=8.5)
    return _save(fig, out_dir, "12_uq_calibration.png")


def plot_13_pareto(out_dir: Path, summaries: list[dict]):
    """13: Accuracy vs speedup Pareto front (marker size ~ parameter count)."""
    fig, ax = plt.subplots(figsize=(7.0, 4.0), constrained_layout=True)
    for s, col in zip(summaries, _model_colors(len(summaries))):
        sp_val = max(float(s.get("speedup", 1.0)), 1e-3)
        err_val = max(float(s.get("rel_m_error", s.get("rel_l2", 1e-6))), 1e-12)
        size = 35.0 + 18.0 * np.log10(max(int(s.get("n_params", 100)), 10))
        ax.scatter(sp_val, err_val, s=size, color=col, edgecolors=PALETTE["charcoal"], lw=0.7)
        ax.annotate(s.get("name", ""), (sp_val, err_val), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(title="Accuracy vs Speedup", xlabel="Speedup vs FOM", ylabel="Rel Error")
    return _save(fig, out_dir, "13_pareto.png")


def plot_14_metrics_bars(out_dir: Path, summaries: list[dict]):
    """14: Multi-model bar chart of Rel Error (log) and High-Correlation Time."""
    names = [s.get("name", f"M{i}") for i, s in enumerate(summaries)]
    errs = [max(float(s.get("rel_m_error", s.get("rel_l2", 1e-6))), 1e-12) for s in summaries]
    t09 = [float(s.get("t_corr_09", 0.0)) for s in summaries]
    t08 = [float(s.get("t_corr_08", 0.0)) for s in summaries]
    xpos = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.6), constrained_layout=True)
    ax1.bar(xpos, errs, color=_model_colors(len(names)))
    ax1.set_yscale("log")
    ax1.set_xticks(xpos, names, rotation=20, ha="right")
    ax1.set(title="Model Relative Error", ylabel="Rel Error")

    ax2.bar(xpos, t08, color=PALETTE["amber"], alpha=0.65, label="r > 0.8")
    ax2.bar(xpos, t09, color=PALETTE["blue"], label="r > 0.9")
    ax2.set_xticks(xpos, names, rotation=20, ha="right")
    ax2.set(title="High-Correlation Time", ylabel="Time")
    ax2.legend(frameon=False, fontsize=8.5)
    return _save(fig, out_dir, "14_metrics_bars.png")


def _fill_union_of_balls(ax, x, u_sorted: np.ndarray, r: np.ndarray, color, alpha: float, bg_rgb, zorder: float, label: str | None = None):
    """Shade the exact 1D union of intervals U_j [u_j(x) - r(x), u_j(x) + r(x)] with uniform alpha."""
    lo, hi = u_sorted[0] - r, u_sorted[-1] + r
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, linewidth=0.0, zorder=zorder, label=label)
    for j in range(u_sorted.shape[0] - 1):
        g_lo = u_sorted[j] + r
        g_hi = u_sorted[j + 1] - r
        gap = g_hi > g_lo
        if np.any(gap):
            ax.fill_between(x, g_lo, g_hi, where=gap, color=bg_rgb, alpha=1.0, linewidth=0.0, zorder=zorder + 0.05)


def plot_15_conformal_snapshots(out_dir: Path, x, t, u_true, u_samples, pt_levels: dict, n_slices: int = 5) -> list[Path]:
    """15: Certified Sample-Based Conformal (Union of Balls) snapshots, combined + per-slice (15a..15e)."""
    idxs = np.unique(np.linspace(0, len(t) - 1, n_slices, dtype=int))
    # Sort alphas ascending so widest guarantee (e.g. 95%, alpha=0.05) is drawn first (outermost)
    ordered = sorted(pt_levels.items(), key=lambda kv: kv[0])
    base_rgb = np.array(to_rgb(PALETTE["blue"]))
    band_alphas = np.linspace(0.18, 0.36, max(1, len(ordered)))

    def _draw_slice(ax, idx, show_labels=True):
        u_s = np.sort(u_samples[:, :, idx], axis=0)                                     # (M, N_x)
        bg_rgb = np.array([1.0, 1.0, 1.0])
        for rank, (alpha, lv) in enumerate(ordered):
            rad = lv["radii_test"][0, :, idx] if lv["radii_test"].ndim == 3 else lv["radii_test"][:, idx]
            if not np.all(np.isfinite(rad)):
                continue
            cov_pct = int(round((1.0 - alpha) * 100))
            a_val = float(band_alphas[rank])
            lbl = f"{cov_pct}% Conformal Bound" if show_labels else None
            _fill_union_of_balls(ax, x, u_s, rad, PALETTE["blue"], a_val, bg_rgb, zorder=1.0 + rank * 0.2, label=lbl)
            bg_rgb = (1.0 - a_val) * bg_rgb + a_val * base_rgb

        # Individual sampled Refiner trajectories (thin continuous lines)
        for j in range(u_samples.shape[0]):
            lbl = f"Samples (M={u_samples.shape[0]})" if (show_labels and j == 0) else None
            ax.plot(x, u_samples[j, :, idx], color=PALETTE["blue"], ls="-", lw=0.75, alpha=0.40, zorder=3.5, label=lbl)
        # Representative prediction (sample 0, continuous) and FOM (dashed)
        ax.plot(x, u_samples[0, :, idx], color=PALETTE["blue"], ls="-", lw=1.4, zorder=4.2, label="Pred (sample 0)" if show_labels else None)
        ax.plot(x, u_true[:, idx], color=PALETTE["charcoal"], ls="--", lw=1.7, zorder=5.5, label="FOM" if show_labels else None)

    n_panels = len(idxs)
    fig, axes = plt.subplots(1, n_panels, figsize=(3.5 * n_panels, 3.8), sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for i, (ax, idx) in enumerate(zip(axes, idxs)):
        _draw_slice(ax, idx, show_labels=(i == 0))
        ax.set(title=f"t={t[idx]:.2f}", xlabel="x")
        if i == 0:
            ax.set_ylabel("u(x, t)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=min(len(labels), 5), frameon=False, fontsize=8.5)
    saved = [_save(fig, out_dir, "15_conformal_snapshots.png")]

    for i, idx in enumerate(idxs):
        fig_s, ax_s = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
        _draw_slice(ax_s, idx, show_labels=True)
        ax_s.set(title=f"Conformal Prediction Bound (t={t[idx]:.2f})", xlabel="x", ylabel="u(x, t)")
        ax_s.legend(frameon=False, ncol=2, fontsize=8.2)
        saved.append(_save(fig_s, out_dir, f"15{chr(ord('a') + i)}_conformal_t{i}.png"))
    return saved


def plot_16_conformal_tube(out_dir: Path, t, min_err_fn, fn_levels: dict, M=None) -> list[Path]:
    """16: Functional (M-norm/L2) certified radius r_t vs. nearest-sample error + coverage audit."""
    ordered = sorted(fn_levels.items(), key=lambda kv: kv[0])
    ylabel = "M-Norm Error / Radius" if M is not None else "L2 Error / Radius"
    cols = [PALETTE["amber"], PALETTE["blue"], PALETTE["sage"], PALETTE["coral"]]

    def _draw_tube(ax):
        err0 = np.maximum(min_err_fn[0] if min_err_fn.ndim == 2 else min_err_fn, 1e-16)
        ax.semilogy(t[1:], err0[1:], color=PALETTE["charcoal"], ls="--", lw=1.7, zorder=5, label="Min Sample Error")
        for idx, (alpha, lv) in enumerate(ordered):
            rad0 = lv["radii_test"][0] if lv["radii_test"].ndim == 2 else lv["radii_test"]
            if not np.all(np.isfinite(rad0[1:])):
                continue
            cov_pct = int(round((1.0 - alpha) * 100))
            col = cols[idx % len(cols)]
            ax.semilogy(t[1:], np.maximum(rad0[1:], 1e-16), color=col, ls="-", lw=1.8, label=f"{cov_pct}% Radius (q={lv['q_hat']:.2f})")
            ax.fill_between(t[1:], 1e-16, np.maximum(rad0[1:], 1e-16), color=col, alpha=0.10)
        ax.set(title="Time-Adaptive Certified Radius", xlabel="t", ylabel=ylabel)
        ax.legend(frameon=False, fontsize=8.2)

    def _draw_cov(ax):
        labels_c = [f"{int(round((1.0 - a) * 100))}%" for a, _ in ordered]
        targets = [1.0 - a for a, _ in ordered]
        emp = [lv["empirical_coverage"] for _, lv in ordered]
        sw_m = [lv["swap_coverage_mean"] for _, lv in ordered]
        sw_s = [lv["swap_coverage_std"] for _, lv in ordered]
        xpos = np.arange(len(ordered))
        w = 0.28
        ax.bar(xpos - w / 2, emp, width=w, color=PALETTE["blue"], label="Test Split")
        ax.bar(xpos + w / 2, sw_m, width=w, yerr=sw_s, capsize=3, color=PALETTE["sage"], alpha=0.85, label="Cross-Swap Mean±Std")
        for x0, tgt in zip(xpos, targets):
            ax.hlines(tgt, x0 - 0.35, x0 + 0.35, colors=PALETTE["coral"], linestyles="--", lw=1.5, label="Target 1-α" if x0 == 0 else None)
        ax.set_xticks(xpos, labels_c)
        ax.set(title="Simultaneous Trajectory Coverage", xlabel="Target Guarantee", ylabel="Empirical Coverage", ylim=(0.0, 1.08))
        ax.legend(frameon=False, fontsize=8.2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8), constrained_layout=True)
    _draw_tube(ax1)
    _draw_cov(ax2)
    saved = [_save(fig, out_dir, "16_conformal_tube.png")]

    fig_a, ax_a = plt.subplots(figsize=(6.8, 3.8), constrained_layout=True)
    _draw_tube(ax_a)
    saved.append(_save(fig_a, out_dir, "16a_conformal_radius.png"))

    fig_b, ax_b = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)
    _draw_cov(ax_b)
    saved.append(_save(fig_b, out_dir, "16b_conformal_coverage.png"))
    return saved


def plot_17_refiner_snapshots(out_dir: Path, x, t, u_true, slice_idxs: np.ndarray, slice_step_preds: list[list[np.ndarray]]) -> list[Path]:
    """17: PDE-Refiner spatial profiles u(x, t_j) and log-scale |u - u_hat_k| across k = 0..K over time."""
    n_panels = len(slice_idxs)
    n_steps_k = len(slice_step_preds[0])
    colors = plt.cm.Blues(np.linspace(0.35, 0.95, n_steps_k))

    def _draw_slice(ax_u, ax_e, idx, step_preds_i, show_labels=False):
        ax_u.plot(x, u_true[:, idx], color=PALETTE["charcoal"], ls="--", lw=1.7, zorder=5, label="FOM" if show_labels else None)
        for k, (pred_k, col) in enumerate(zip(step_preds_i, colors)):
            lbl = f"k={k}" if show_labels else None
            ax_u.plot(x, pred_k, color=col, ls="-", lw=1.4, zorder=2.0 + 0.1 * k, label=lbl)
            ax_e.semilogy(x, np.maximum(np.abs(u_true[:, idx] - pred_k), 1e-12), color=col, ls="-", lw=1.2, zorder=2.0 + 0.1 * k, label=lbl)

    fig, axes = plt.subplots(2, n_panels, figsize=(3.4 * n_panels, 5.8), sharex=True, sharey="row", constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, (idx, sp_i) in enumerate(zip(slice_idxs, slice_step_preds)):
        _draw_slice(axes[0, i], axes[1, i], idx, sp_i, show_labels=(i == 0))
        axes[0, i].set(title=f"t={t[idx]:.2f}")
        axes[1, i].set(xlabel="x")
        if i == 0:
            axes[0, i].set_ylabel("u(x, t)")
            axes[1, i].set_ylabel("|u - u_hat_k|")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=min(len(labels), 6), frameon=False, fontsize=8.5)
    saved = [_save(fig, out_dir, "17_refiner_snapshots.png")]

    for i, (idx, sp_i) in enumerate(zip(slice_idxs, slice_step_preds)):
        fig_s, (ax_u, ax_e) = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True, constrained_layout=True)
        _draw_slice(ax_u, ax_e, idx, sp_i, show_labels=True)
        ax_u.set(title=f"Refiner Spatial Evolution (t={t[idx]:.2f})", ylabel="u(x, t)")
        ax_u.legend(frameon=False, ncol=min(n_steps_k + 1, 5), fontsize=8.2)
        ax_e.set(xlabel="x", ylabel="|u - u_hat_k|")
        saved.append(_save(fig_s, out_dir, f"17{chr(ord('a') + i)}_refiner_t{i}.png"))
    return saved


def plot_all(out_dir: str | Path, plots="all", **ctx) -> list[Path]:
    """
    Dispatch numbered plots (1..17) when `plots == "all"` or its integer ID is in `plots`.
    `u_pred` may be a single (nx, nt) array or a dict {model_name: (nx, nt)} for comparisons.
    """
    out = Path(out_dir)
    selected = set(range(1, 18)) if plots == "all" else {int(i) for i in plots}
    saved = []

    has_field = all(k in ctx and ctx[k] is not None for k in ("x", "t", "u_true", "u_pred"))
    if 1 in selected and has_field and not isinstance(ctx["u_pred"], dict):
        saved.extend(plot_01_spacetime(out, ctx["x"], ctx["t"], ctx["u_true"], ctx["u_pred"]))
    if 2 in selected and has_field:
        saved.extend(plot_02_snapshots(out, ctx["x"], ctx["t"], ctx["u_true"], ctx["u_pred"]))
    if 3 in selected and has_field:
        saved.append(plot_03_rollout_error(out, ctx["t"], ctx["u_true"], ctx["u_pred"], ctx.get("M")))
    if 4 in selected and has_field:
        saved.append(plot_04_correlation(out, ctx["t"], ctx["u_true"], ctx["u_pred"]))
    if 5 in selected and has_field:
        dx = float(ctx["x"][1] - ctx["x"][0]) if len(ctx["x"]) > 1 else 1.0
        saved.extend(plot_05_invariants(out, ctx["t"], ctx["u_true"], ctx["u_pred"], ctx.get("M"), dx))
    if 6 in selected and has_field:
        saved.extend(plot_06_spectrum(out, ctx["u_true"], ctx["u_pred"]))
    if 7 in selected and all(k in ctx and ctx[k] is not None for k in ("u_true", "step_preds", "sigmas")):
        saved.extend(plot_07_refiner_steps(out, ctx["u_true"][:, -1], ctx["step_preds"], ctx["sigmas"]))
    if 8 in selected and ctx.get("model") is not None:
        res = plot_08_operator_diag(out, ctx["model"], ctx.get("x"))
        if res is not None:
            saved.append(res)
    if 9 in selected and ctx.get("train_metrics") is not None:
        saved.append(plot_09_losses(out, ctx["train_metrics"]))
    if 10 in selected and ctx.get("eigenvals") is not None and ctx.get("n_modes") is not None:
        saved.append(plot_10_pod_spectrum(out, ctx["eigenvals"], ctx["n_modes"]))
    if 11 in selected and has_field and (ctx.get("p_idx") is not None or ctx.get("error_dict") is not None):
        saved.append(plot_11_deim_error(out, ctx["x"], ctx["u_true"][:, -1], ctx.get("p_idx"), ctx.get("error_dict")))
    if 12 in selected and all(k in ctx and ctx[k] is not None for k in ("x", "u_true", "u_mean", "u_std")):
        saved.append(plot_12_uq_calibration(out, ctx["x"], ctx["u_true"][:, -1], ctx["u_mean"][:, -1], ctx["u_std"][:, -1], ctx.get("uq_times"), ctx.get("true_times")))
    if 13 in selected and ctx.get("summaries"):
        saved.append(plot_13_pareto(out, ctx["summaries"]))
    if 14 in selected and ctx.get("summaries"):
        saved.append(plot_14_metrics_bars(out, ctx["summaries"]))
    vr = ctx.get("verify_results")
    if vr is not None:
        if 15 in selected and all(k in ctx and ctx[k] is not None for k in ("x", "t")):
            saved.extend(plot_15_conformal_snapshots(
                out, ctx["x"], vr["t"], vr["u_test_true"][0], vr["u_test_samples"][0], vr["pointwise"]["levels"]
            ))
        if 16 in selected:
            saved.extend(plot_16_conformal_tube(
                out, vr["t"], vr["functional"]["min_err_test"], vr["functional"]["levels"], ctx.get("M")
            ))
    if 17 in selected and all(ctx.get(k) is not None for k in ("x", "t", "u_true", "refiner_slice_idxs", "refiner_slice_preds")):
        saved.extend(plot_17_refiner_snapshots(
            out, ctx["x"], ctx["t"], ctx["u_true"], ctx["refiner_slice_idxs"], ctx["refiner_slice_preds"]
        ))

    return saved
