"""Load and compare multiple trained ROMs, Neural Operators, and PDERefiner checkpoints."""
import json
from pathlib import Path
import numpy as np
import torch

from src.models.deeponet import DeepONetwork
from src.models.fno import FourierNeuralOperator
from src.models.gno import GraphNeuralOperator
from src.models.refiner import PDERefiner
from src.models.rom import AutoencoderROM, NIROM, QuadraticROM, ROM
from src.models.unet import UNet
from src.train import rollout
from src.vis import plot_all

_MODELS = {
    "ROM": ROM,
    "NIROM": NIROM,
    "QuadraticROM": QuadraticROM,
    "AutoencoderROM": AutoencoderROM,
    "DeepONetwork": DeepONetwork,
    "FourierNeuralOperator": FourierNeuralOperator,
    "GraphNeuralOperator": GraphNeuralOperator,
    "UNet": UNet,
}


def _retrieve_list_of_models(paths_or_dir: str | Path | list) -> list[Path]:
    """Resolve a folder (globbing *.npz and *.pt) or an explicit list of checkpoint paths."""
    if isinstance(paths_or_dir, (list, tuple)):
        paths = [Path(p) for p in paths_or_dir]
    else:
        root = Path(paths_or_dir)
        paths = sorted(list(root.glob("*.npz")) + list(root.glob("*.pt")))
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Checkpoint(s) not found: {missing}")
    return paths


def _count_rom_params(model: ROM) -> int:
    total = int(model.V.size) if model.V is not None else 0
    if isinstance(model, AutoencoderROM):
        total += sum(p.numel() for p in model.parameters())
    if getattr(model, "rbf_weights", None) is not None:
        total += int(model.rbf_weights.size)
    return total


def _load_checkpoint(path: Path, system, device: str) -> tuple[object, dict]:
    """Reconstruct any self-describing ROM (.npz/.pt) or Neural Operator/PDERefiner (.pt) checkpoint."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            model_name = str(data["model_name"])
            params = json.loads(str(data["params_json"]))
        model = _MODELS[model_name](params)
        model.load(path, system=system)
        meta = {"name": path.stem, "model_type": model_name, "is_rom": True, "stride": 1, "residual": True, "s_out": 1.0, "n_params": _count_rom_params(model)}
        return model, meta

    if path.suffix == ".pt":
        payload = torch.load(path, map_location=device, weights_only=False)
        if "model_name" in payload and payload["model_name"] == "AutoencoderROM":
            model = AutoencoderROM(payload["params"])
            model.load(path, system=system)
            meta = {"name": path.stem, "model_type": "AutoencoderROM", "is_rom": True, "stride": 1, "residual": True, "s_out": 1.0, "n_params": _count_rom_params(model)}
            return model, meta

        cfg = payload["config"]
        model_name = cfg["model"]["name"]
        model = _MODELS[model_name](cfg["model"]["params"])
        if cfg["model"]["refine"] is True:
            model = PDERefiner(backbone=model, params=cfg["model"]["refiner_params"])
            model_name = f"{model_name}+Refiner"
        model.load_state_dict(payload["state_dict"])
        model = model.to(device).eval()
        meta = {
            "name": path.stem,
            "model_type": model_name,
            "is_rom": False,
            "stride": int(cfg["data"]["stride"]),
            "residual": bool(cfg["data"]["residual"]),
            "s_out": float(payload["s_out"]),
            "n_params": sum(p.numel() for p in model.parameters()),
        }
        return model, meta

    raise ValueError(f"Unsupported checkpoint extension: {path.suffix}")


def _rollout_model(model, meta: dict, data_test: dict, device: str) -> tuple[np.ndarray, float]:
    """Run full test rollout for one model; returns (u_pred_all (n_test, nx, n_sub), mean_time_s)."""
    u_true = data_test["u"]                                         # (n_test, nx, n_saved)
    params = data_test["params"]                                    # (n_test,)
    t = data_test["t"]                                              # (n_saved,)
    n_test, _, n_saved = u_true.shape

    if meta["is_rom"]:
        preds, times = [], []
        for i in range(n_test):
            if isinstance(model, AutoencoderROM) and not model.do_intrusive:
                u_p, _, info = model.predict(X_raw_test=data_test["X_raw"][i * n_saved : (i + 1) * n_saved])
            elif isinstance(model, NIROM) and not isinstance(model, AutoencoderROM):
                u_p, _, info = model.predict(X_raw_test=data_test["X_raw"][i * n_saved : (i + 1) * n_saved])
            else:
                u_p, _, info = model.predict(u0=u_true[i, :, 0], peclet=float(params[i]))
            preds.append(u_p)
            times.append(float(info["Elapsed"]))
        return np.stack(preds, axis=0), float(np.mean(times))

    stride = meta["stride"]
    n_steps = u_true[:, :, ::stride].shape[-1] - 1
    u0 = torch.tensor(u_true[:, :, 0], dtype=torch.float32)[:, None, :]       # (n_test, 1, nx)
    cond = torch.tensor(params, dtype=torch.float32).reshape(n_test, 1)       # (n_test, 1)
    traj, info = rollout(model, u0, n_steps=n_steps, cond=cond, s_out=meta["s_out"], residual=meta["residual"], device=device)
    # Reorder (n_test, n_steps + 1, 1, nx) -> (n_test, nx, n_steps + 1)
    u_pred = traj[:, :, 0, :].cpu().numpy().transpose(0, 2, 1).astype(np.float64)
    return u_pred, float(info["Elapsed"]) / max(1, n_test)


def _high_corr_time(u_true: np.ndarray, u_pred: np.ndarray, t: np.ndarray, thr: float) -> float:
    """First time t where mean spatial Pearson correlation drops below `thr`."""
    a = u_true - u_true.mean(axis=1, keepdims=True)
    b = u_pred - u_pred.mean(axis=1, keepdims=True)
    r = (np.sum(a * b, axis=1) / (np.sqrt(np.sum(a ** 2, axis=1) * np.sum(b ** 2, axis=1)) + 1e-15)).mean(axis=0)
    below = np.where(r < thr)[0]
    return float(t[below[0]]) if len(below) > 0 else float(t[-1])


def _summarize(name: str, meta: dict, u_pred: np.ndarray, u_true: np.ndarray, t: np.ndarray, M, fom_time: float, eval_time: float) -> dict:
    diff = u_pred - u_true
    mse = float(np.mean(diff ** 2))
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(u_true) + 1e-15))
    summary = {
        "name": name,
        "model_type": meta["model_type"],
        "rel_l2": rel_l2,
        "mse": mse,
        "t_corr_09": _high_corr_time(u_true, u_pred, t, 0.9),
        "t_corr_08": _high_corr_time(u_true, u_pred, t, 0.8),
        "eval_time_s": eval_time,
        "speedup": float(fom_time / eval_time) if eval_time > 0 else 0.0,
        "n_params": int(meta["n_params"]),
    }
    if M is not None and M.shape[0] == diff.shape[1]:
        num_sq = sum(float(np.sum(diff[i] * (M @ diff[i]))) for i in range(len(diff)))
        den_sq = sum(float(np.sum(u_true[i] * (M @ u_true[i]))) for i in range(len(u_true)))
        summary["rel_m_error"] = float(np.sqrt(max(num_sq, 0.0)) / (np.sqrt(max(den_sq, 0.0)) + 1e-15))
    return summary


def compare(config: dict, system, data_test: dict) -> list[dict]:
    """
    Load all checkpoints listed in config["compare"]["paths"], evaluate on `data_test`,
    print a summary table, save comparison.json, and generate multi-model plots via src.vis.
    """
    cmp_cfg = config["compare"]
    device = config["device"]
    out_dir = Path(cmp_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = _retrieve_list_of_models(cmp_cfg["paths"])
    fom_time = float(np.mean(data_test["fom_times"]))
    M = getattr(system, "M", None)

    summaries = []
    preds_plot = {}
    t_plot = data_test["t"]
    u_true_plot = data_test["u"][0]

    for path in paths:
        model, meta = _load_checkpoint(path, system=system, device=device)
        u_pred_all, eval_time = _rollout_model(model, meta, data_test, device=device)
        stride = meta["stride"]
        u_true_eval = data_test["u"][:, :, ::stride]
        t_eval = data_test["t"][::stride]

        summary = _summarize(meta["name"], meta, u_pred_all, u_true_eval, t_eval, M, fom_time, eval_time)
        summaries.append(summary)
        # Keep trajectory 0 on common time grid for multi-model overlay plots
        if stride == 1:
            preds_plot[meta["name"]] = u_pred_all[0]

    # Save JSON summary and print compact comparison table
    with open(out_dir / "comparison.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    header = f"{'Model':<22} {'Type':<20} {'RelErr':>10} {'t_09':>7} {'t_08':>7} {'Speedup':>9} {'Params':>9}"
    print(header + "\n" + "-" * len(header))
    for s in summaries:
        err = s.get("rel_m_error", s["rel_l2"])
        print(f"{s['name']:<22} {s['model_type']:<20} {err:>10.3e} {s['t_corr_09']:>7.2f} {s['t_corr_08']:>7.2f} {s['speedup']:>8.1f}x {s['n_params']:>9d}")

    # Generate multi-model plots via src.vis
    plot_ids = cmp_cfg["plots"]
    plot_all(
        out_dir,
        plots=plot_ids,
        x=system.x,
        t=t_plot,
        u_true=u_true_plot,
        u_pred=preds_plot if preds_plot else None,
        M=M,
        summaries=summaries,
    )
    return summaries
