"""Minimal main entry point for training, evaluating, plotting, comparing, and saving PDE surrogates."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import yaml

from src.compare import compare
from src.data import get_data
from src.models.deeponet import DeepONetwork
from src.models.fno import FourierNeuralOperator
from src.models.gno import GraphNeuralOperator
from src.models.refiner import PDERefiner
from src.models.rom import AutoencoderROM, NIROM, QuadraticROM, ROM
from src.models.unet import UNet
from src.systems import AdvectionSystem, BurgersSystem, KdvSystem, KuramotoSystem
from src.train import evaluate, rollout, train
from src.verify.ball import run_sample_conformal
from src.vis import plot_all

SYSTEMS = {
    "AdvectionSystem": AdvectionSystem,
    "BurgersSystem": BurgersSystem,
    "KuramotoSystem": KuramotoSystem,
    "KdvSystem": KdvSystem,
}

MODELS = {
    "ROM": ROM,
    "NIROM": NIROM,
    "QuadraticROM": QuadraticROM,
    "AutoencoderROM": AutoencoderROM,
    "DeepONetwork": DeepONetwork,
    "FourierNeuralOperator": FourierNeuralOperator,
    "GraphNeuralOperator": GraphNeuralOperator,
    "UNet": UNet,
}


def main(config: dict):
    # Seed & Flags
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    mode = config["mode"]
    device = config["device"]
    verify = config["verification"]["do"]
    plot = config["plot"]["do"]
    save = config["save"]["do"]

    # Build PDE system & data splits
    system = SYSTEMS[config["system"]["name"]](config["system"]["params"])
    print("System is ready.", flush=True)
    data_train, data_val, data_test = get_data(system=system, params=config["data"])
    print("Data is loaded.", flush=True)

    if mode == "compare":
        compare_metrics = compare(config=config, system=system, data_test=data_test)
        print("Comparison is complete.", flush=True)
        return {"compare_metrics": compare_metrics}

    # Build model (+ optional PDE-Refiner wrapper)
    model = MODELS[config["model"]["name"]](config["model"]["params"])
    if config["model"]["refine"] is True:
        model = PDERefiner(backbone=model, params=config["model"]["refiner_params"])

    is_rom = isinstance(model, ROM)
    if not is_rom:
        model = model.to(device)
    print("Model is built.", flush=True)

    train_metrics = None
    eval_metrics = None
    verify_results = None
    u_pred = None

    # Load checkpoint
    if mode == "load":
        ckpt_path = Path(config["load"]["path"]) / config["load"]["checkpoint"]
        if is_rom:
            model.load(ckpt_path, system=system)
        else:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
        print("Checkpoint is loaded.", flush=True)

    # Train / Fit
    if mode == "train":
        if is_rom:
            if isinstance(model, (NIROM, AutoencoderROM)):
                train_metrics = model.fit(system=system, snapshots=data_train["snapshots"], X_raw=data_train["X_raw"])
            else:
                train_metrics = model.fit(system=system, snapshots=data_train["snapshots"])
        else:
            train_metrics = train(system=system, model=model, train_data=data_train["loader"], val_data=data_val["loader"], params=config["train"])
        print("Training is complete.", flush=True)

    # Evaluate (+ produce test trajectory 0 rollout for plotting)
    if mode in ("train", "eval", "load"):
        if is_rom:
            n_saved = len(data_test["t"])
            if isinstance(model, AutoencoderROM) and not model.do_intrusive:
                u_pred, _, pred_info = model.predict(X_raw_test=data_test["X_raw"][:n_saved])
            elif isinstance(model, NIROM) and not isinstance(model, AutoencoderROM):
                u_pred, _, pred_info = model.predict(X_raw_test=data_test["X_raw"][:n_saved])
            else:
                u_pred, _, pred_info = model.predict(u0=data_test["u"][0, :, 0], peclet=float(data_test["params"][0]))
            eval_metrics = model.compute_metrics(u_pred=u_pred, u_true=data_test["u"][0], fom_time=float(data_test["fom_times"][0]), rom_time=pred_info["Elapsed"])
        else:
            eval_metrics = evaluate(system=system, model=model, test_data=data_test["loader"], params=config["train"])
            stride = config["data"]["stride"]
            n_steps = data_test["u"][0, :, ::stride].shape[-1] - 1
            u0 = torch.tensor(data_test["u"][0, :, 0], dtype=torch.float32).view(1, 1, -1)
            cond = torch.tensor([[float(data_test["params"][0])]], dtype=torch.float32)
            traj, _ = rollout(model, u0, n_steps=n_steps, cond=cond, s_out=data_train["s_out"], residual=config["data"]["residual"], device=device)
            u_pred = traj[0, :, 0, :].cpu().numpy().T.astype(np.float64)
        print("Evaluation is complete.", flush=True)

    # Verification / Uncertainty Quantification pipeline
    if verify is True:
        v_cfg = config["verification"]
        v_name = v_cfg.get("name", "ball")
        if v_name == "ball":
            verify_results = run_sample_conformal(
                model=model,
                system=system,
                data_cal=data_val,
                data_test=data_test,
                data_params=config["data"],
                verify_params=v_cfg,
                s_out=data_train["s_out"],
                device=device,
            )
            for fam in ("pointwise", "functional"):
                for tag, stats in verify_results["summary"][fam].items():
                    print(
                        f"UQ [{fam} | {tag}]: cov={stats['empirical_coverage']:.3f} "
                        f"(swap={stats['swap_coverage_mean']:.3f}±{stats['swap_coverage_std']:.3f}), "
                        f"q={stats['q_hat']:.3f} (k={stats['k_idx']}/{verify_results['n_cal']}), "
                        f"mean_r={stats['mean_radius']:.4f}",
                        flush=True,
                    )
            summary_dir = Path(config["plot"]["out_dir"]) if plot else Path(config["save"]["path"])
            summary_dir.mkdir(parents=True, exist_ok=True)
            with open(summary_dir / "verification_summary.json", "w", encoding="utf-8") as f:
                json.dump(verify_results["summary"], f, indent=2)
        else:
            raise ValueError(f"Unknown verification method: {v_name}")
        print("Verification is complete.", flush=True)

    # Plotting pipeline
    if plot is True:
        stride = 1 if is_rom else config["data"]["stride"]
        deim_ops = getattr(model, "_deim_ops", None)
        u_true_plot = data_test["u"][0, :, ::stride]
        step_preds, sigmas = None, None
        refiner_slice_idxs, refiner_slice_preds = None, None
        if getattr(model, "is_refiner", False) and u_true_plot.shape[-1] >= 2:
            model.eval()
            u_prev_t = torch.tensor(u_true_plot[:, -2], dtype=torch.float32, device=device).view(1, 1, -1)
            cond_t = torch.tensor([[float(data_test["params"][0])]], dtype=torch.float32, device=device)
            _, inter = model.predict_step(u_prev_t, cond_t, return_intermediates=True)
            s_out = data_train["s_out"]
            residual = config["data"]["residual"]
            step_preds = [
                (u_true_plot[:, -2] + s_out * p_k[0, 0].cpu().numpy()) if residual else p_k[0, 0].cpu().numpy()
                for p_k in inter
            ]
            sigmas = model.schedule.sigmas.detach().cpu().numpy()
            # Intermediate refinement snapshots across time slices for plot 17
            refiner_slice_idxs = np.unique(np.linspace(1, u_true_plot.shape[-1] - 1, 5, dtype=int))
            refiner_slice_preds = []
            u_src = u_pred if (u_pred is not None and u_pred.shape == u_true_plot.shape) else u_true_plot
            for s_idx in refiner_slice_idxs:
                u_prev_s = torch.tensor(u_src[:, s_idx - 1], dtype=torch.float32, device=device).view(1, 1, -1)
                _, inter_s = model.predict_step(u_prev_s, cond_t, return_intermediates=True)
                refiner_slice_preds.append([
                    (u_src[:, s_idx - 1] + s_out * p_k[0, 0].cpu().numpy()) if residual else p_k[0, 0].cpu().numpy()
                    for p_k in inter_s
                ])
        plot_all(
            out_dir=config["plot"]["out_dir"],
            plots=config["plot"]["plots"],
            x=system.x,
            t=data_test["t"][::stride],
            u_true=u_true_plot,
            u_pred=u_pred,
            M=getattr(system, "M", None),
            model=model.backbone if getattr(model, "is_refiner", False) else model,
            step_preds=step_preds,
            sigmas=sigmas,
            train_metrics=train_metrics,
            eigenvals=getattr(model, "eigenvals", None),
            n_modes=getattr(model, "number_modes", None),
            p_idx=deim_ops["p_idx"] if deim_ops is not None else None,
            error_dict={"Proj": eval_metrics["projection_error"], "ROM": eval_metrics["rel_m_error"]} if is_rom and eval_metrics else None,
            u_mean=verify_results["u_test_mean"][0] if verify_results is not None else None,
            u_std=verify_results["u_test_std"][0] if verify_results is not None else None,
            uq_times=verify_results["uq_times"] if verify_results is not None else None,
            true_times=verify_results["true_times"] if verify_results is not None else None,
            verify_results=verify_results,
            refiner_slice_idxs=refiner_slice_idxs,
            refiner_slice_preds=refiner_slice_preds,
        )
        print("Plots are saved.", flush=True)

    # Save checkpoint
    if save is True:
        save_dir = Path(config["save"]["path"])
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = save_dir / config["save"]["checkpoint"]
        if is_rom:
            model.save(ckpt_path)
        else:
            torch.save({"state_dict": model.state_dict(), "s_out": data_train["s_out"], "config": config}, ckpt_path)
        print("Checkpoint is saved.", flush=True)

    return {
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "verify_metrics": verify_results["summary"] if verify_results is not None else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SciML Surrogate & PDE-Refiner Pipeline")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    args = parser.parse_args()

    # Brief, complete smoke-test config (fast in space, time, and params; tests full pipeline)
    config = {
        "mode": "train",                                    # train | load | eval | compare
        "seed": 42,
        "device": "cpu",                                    # cuda | xpu | cpu
        "data": {
            "load": {
                "do_load": False,
                "path": None
            },
            "force_recompute": False,
            "n_train": 3,
            "n_val": 1,
            "n_test": 1,
            "batch_size": 16,
            "stride": 1,
            "residual": True,
        },
        "system": {
            "name": "BurgersSystem",                        # BurgersSystem | KuramotoSystem | AdvectionSystem
            "params": {
                "seed": 42,
                "n_samples": 5,
                "dt": 5e-4,                                 # Stable for nx=65 (h=1/64), Pe>=50: h^2*Pe/6 = 2.0e-3
                "t_final": 0.25,
                "dtau": 0.01,                               # 26 snapshots per trajectory
                "peclet_range": (50.0, 120.0),
                "initial_condition": {
                    "type": "gaussian",
                    "x0_range": (0.2, 0.25),
                    "w0_range": (0.04, 0.05),
                },
                "FEM": {
                    "domain": (0.0, 1.0),
                    "number_points": 65,                    # 63 interior DOFs (fast smoke mesh)
                },
            },
        },
        "model": {
            "name": "ROM",                                  # ROM | NIROM | AutoencoderROM | DeepONetwork | FourierNeuralOperator | UNet
            "refine": False,
            "params": {
                "number_modes": 6,
                "basis_mode": "POD",
                "deim_use": True,
                "deim_modes": 10,
            },
            "refiner_params": {
                "mode": "v_pred",                           # v_pred | explicit
                "number_refinement_steps": 2,
                "min_noise_variance": 1e-4,
            },
        },
        "train": {
            "device": "cpu",
            "number_epochs": 5,
            "lr": 1e-3,
            "lr_min": 1e-5,
            "weight_decay": 1e-5,
            "grad_clip": 1.0,
            "loss": "mse",                                  # mse | rel_l2
            "eval_every": 5,
            "ema_decay": 0.99,
            "restore_best": True,
            "verbose": True,
        },
        "verification": {
            "do": False,
            "name": "bound",
        },
        "plot": {
            "do": True,
            "out_dir": "results/smoke_burgers_deim",
            "plots": "all",                                 # "all" or list of plot IDs e.g. [1, 2, 3, 10, 11]
        },
        "compare": {
            "paths": "results/checkpoints",                 # folder or explicit list of .npz/.pt paths
            "out_dir": "results/comparison",
            "plots": [2, 3, 4, 5, 6, 13, 14],
        },
        "load": {
            "path": "results/checkpoints",
            "checkpoint": "burgers_deim.npz",
        },
        "save": {
            "do": True,
            "path": "results/checkpoints",
            "checkpoint": "burgers_deim.npz",
        },
    }

    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

    results = main(config=config)
    if results.get("eval_metrics") is not None:
        print("Done! Eval metrics:", {k: (round(v, 5) if isinstance(v, float) else type(v).__name__) for k, v in results["eval_metrics"].items()})
