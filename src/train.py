"""Training, step-based validation, evaluation, and rollout pipelines for neural operators."""
import contextlib
import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.systems.abstract import System

VERBOSE = True


class EMA:
    """Exponential Moving Average of trainable weights"""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for n, p in model.named_parameters():
            if n in self.shadow:
                if self.shadow[n].device != p.device:
                    self.shadow[n] = self.shadow[n].to(p.device)
                self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @contextlib.contextmanager
    def apply(self, model: nn.Module):
        """Temporarily swap EMA weights into `model` for validation/evaluation."""
        backup = {}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in self.shadow:
                    backup[n] = p.detach().clone()
                    p.copy_(self.shadow[n].to(p.device))
        try: yield
        finally:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in backup:
                        p.copy_(backup[n])


def _unpack_batch(batch, device: torch.device):
    """Unpack DataLoader batch of (u_prev, target) or (u_prev, target, param) onto `device`."""
    if len(batch) == 2:
        u_prev, target = batch
        param = None
    elif len(batch) == 3:
        u_prev, target, param = batch
        param = param.to(device=device, dtype=torch.float32)
    else:
        raise ValueError(f"Expected batch of length 2 or 3, got {len(batch)}")
    return (u_prev.to(device=device, dtype=torch.float32),
            target.to(device=device, dtype=torch.float32),
            param)


def _rel_l2_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Batch-mean relative L2 loss over spatial/channel dimensions."""
    B = pred.shape[0]
    diff = (pred - target).reshape(B, -1)
    targ = target.reshape(B, -1)
    num = torch.linalg.vector_norm(diff, dim=-1)
    den = torch.linalg.vector_norm(targ, dim=-1)
    return torch.mean(num / (den + 1e-8))


@torch.no_grad()
def evaluate(system: System | None,
             model: nn.Module,
             test_data: DataLoader,
             params: dict,
             ) -> dict:
    """
    Evaluate a neural operator (or PDERefiner) on `test_data`.
    Computes objective loss, one-step MSE, relative L2, L_inf, optional M-norm error, and timing.
    """
    device = torch.device(params["device"])
    loss_type = params["loss"]
    is_refiner = getattr(model, "is_refiner", False)
    use_m_norm = system is not None and hasattr(system, "M") and system.M is not None

    model.eval()
    total_loss = 0.0
    total_mse_sum = 0.0
    total_elems = 0
    rel_l2_sum = 0.0
    max_abs = 0.0
    m_numerator_sq = 0.0
    m_denominator_sq = 0.0
    n_samples = 0

    rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    rng_ctx = torch.random.fork_rng(devices=rng_devices) if is_refiner else contextlib.nullcontext()

    t_start = time.perf_counter()
    with rng_ctx:
        if is_refiner:
            torch.manual_seed(0)
        for batch in test_data:
            u_prev, target, cond = _unpack_batch(batch, device)
            B = target.shape[0]

            if is_refiner:
                K = model.schedule.number_steps
                loss = sum(model.compute_loss(target, u_prev, cond, k=torch.full((B,), kv, dtype=torch.long, device=device)) for kv in range(K + 1)) / (K + 1)
                pred = model.predict_step(u_prev, cond)
            else:
                pred = model.predict_step(u_prev, cond) if hasattr(model, "predict_step") else model(u_prev, cond)
                loss = _rel_l2_loss(pred, target) if loss_type == "rel_l2" else F.mse_loss(pred, target)

            difference = pred - target
            total_loss += float(loss.item()) * B
            total_mse_sum += float(torch.sum(difference ** 2).item())
            total_elems += difference.numel()

            difference_flat = difference.reshape(B, -1)
            target_flat = target.reshape(B, -1)
            batch_rel = torch.linalg.vector_norm(difference_flat, dim=-1) / (torch.linalg.vector_norm(target_flat, dim=-1) + 1e-8)
            rel_l2_sum += float(torch.sum(batch_rel).item())
            max_abs = max(max_abs, float(torch.max(torch.abs(difference)).item()))

            if use_m_norm and system.M.shape[0] == difference.shape[-1]:
                d_np = difference.detach().cpu().numpy().reshape(-1, difference.shape[-1])
                t_np = target.detach().cpu().numpy().reshape(-1, target.shape[-1])
                m_numerator_sq += float(np.sum(d_np * (d_np @ system.M)))
                m_denominator_sq += float(np.sum(t_np * (t_np @ system.M)))
            n_samples += B

    eval_time = time.perf_counter() - t_start
    metrics = {"loss": total_loss / max(1, n_samples),
               "mse": total_mse_sum / max(1, total_elems),
               "rel_l2": rel_l2_sum / max(1, n_samples),
               "max_abs_error": max_abs,
               "eval_time_s": eval_time,
               "ms_per_sample": 1e3 * eval_time / max(1, n_samples)}
    if use_m_norm and m_denominator_sq > 0.0:
        metrics["rel_m_error"] = float(np.sqrt(max(m_numerator_sq, 0.0)) / (np.sqrt(m_denominator_sq) + 1e-15))
    return metrics


def train(system: System | None,
          model: nn.Module,
          train_data: DataLoader,
          val_data: DataLoader | None,
          params: dict
          ) -> dict:
    """General training pipeline for Neural Operators and PDERefiner"""
    device = torch.device(params["device"])
    epochs = params["number_epochs"]
    lr = params["lr"]
    lr_min = params["lr_min"]
    weight_decay = params["weight_decay"]
    grad_clip = params["grad_clip"]
    loss_type = params["loss"]
    eval_every = params["eval_every"]
    ema_decay = params["ema_decay"]
    restore_best = params["restore_best"]

    model = model.to(device)
    is_refiner = getattr(model, "is_refiner", False)
    number_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_data))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr_min)
    ema = EMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    train_loss_steps = []
    train_loss_epochs = []
    eval_steps = []
    val_history = []
    best_val_loss = float("inf")
    best_step = 0
    best_state = None
    global_step = 0

    def _run_validation(step_idx: int):
        nonlocal best_val_loss, best_step, best_state
        if val_data is None:
            return
        ctx = ema.apply(model) if ema is not None else contextlib.nullcontext()
        with ctx:
            val_metrics = evaluate(system, model, val_data, params)
            val_score = val_metrics["mse"] if is_refiner else val_metrics["loss"]
            if val_score < best_val_loss:
                best_val_loss = val_score
                best_step = step_idx
                best_state = copy.deepcopy(model.state_dict())
        eval_steps.append(step_idx)
        val_history.append(val_metrics)
        model.train()
        if params.get("verbose", VERBOSE):
            tqdm.write(
                f"[Step {step_idx:5d}/{total_steps}] "
                f"train_loss={train_loss_steps[-1]:.3e} | "
                f"val_loss={val_metrics['loss']:.3e} | "
                f"val_rel_l2={val_metrics['rel_l2']:.3e} | "
                f"lr={scheduler.get_last_lr()[0]:.2e}"
            )

    t_start = time.perf_counter()
    model.train()

    pbar = tqdm(range(1, epochs + 1), desc="Train", unit="ep", disable=not params.get("verbose", VERBOSE))
    for epoch in pbar:
        epoch_loss_sum = 0.0
        epoch_samples = 0

        for batch in train_data:
            u_prev, target, cond = _unpack_batch(batch, device)
            B = target.shape[0]

            optimizer.zero_grad(set_to_none=True)
            if is_refiner:
                loss = model.compute_loss(target, u_prev, cond)
            else:
                pred = model(u_prev, cond)
                loss = _rel_l2_loss(pred, target) if loss_type == "rel_l2" else F.mse_loss(pred, target)

            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            scheduler.step()
            if ema is not None: ema.update(model)

            global_step += 1
            loss_val = float(loss.item())
            train_loss_steps.append(loss_val)
            epoch_loss_sum += loss_val * B
            epoch_samples += B

            if eval_every > 0 and global_step % eval_every == 0:
                _run_validation(global_step)

        epoch_loss = epoch_loss_sum / max(1, epoch_samples)
        train_loss_epochs.append(epoch_loss)
        pbar.set_postfix(loss=f"{epoch_loss:.3e}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

    # Ensure final step is always evaluated if not already triggered
    if val_data is not None and (not eval_steps or eval_steps[-1] != global_step):
        _run_validation(global_step)

    train_time = time.perf_counter() - t_start

    # Restore best validation weights (or EMA weights if no validation split was given)
    if restore_best and best_state is not None:
        model.load_state_dict(best_state)
    elif ema is not None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in ema.shadow:
                    p.copy_(ema.shadow[n].to(p.device))

    return {
        "train_time_s": train_time,
        "number_params": number_params,
        "total_steps": global_step,
        "train_loss_steps": train_loss_steps,
        "train_loss_epochs": train_loss_epochs,
        "eval_steps": eval_steps,
        "val_history": val_history,
        "best_val_loss": best_val_loss if best_state is not None else None,
        "best_step": best_step if best_state is not None else None,
    }


@torch.no_grad()
def rollout(model: nn.Module,
            u0: torch.Tensor,
            n_steps: int,
            cond: torch.Tensor | None = None,
            s_out: float = 1.0,
            residual: bool = True,
            n_samples: int = 1,
            device: str | torch.device = "cpu"
            ) -> tuple[torch.Tensor, dict]:
    """Autoregressive trajectory rollout"""
    dev = torch.device(device)
    model.eval()
    u0_t = u0.to(device=dev, dtype=torch.float32)
    cond_t = None if cond is None else cond.to(device=dev, dtype=torch.float32)

    t_start = time.perf_counter()
    if getattr(model, "is_refiner", False):
        traj = model.rollout(u0_t, n_steps=n_steps, cond=cond_t, s_out=s_out, residual=residual, n_samples=n_samples)
    else:
        B, C, M = u0_t.shape
        traj = torch.empty((B, n_steps + 1, C, M), device=dev, dtype=u0_t.dtype)
        traj[:, 0] = u0_t
        u_curr = u0_t
        for t in range(n_steps):
            pred = model.predict_step(u_curr, cond_t) if hasattr(model, "predict_step") else model(u_curr, cond_t)
            u_curr = u_curr + s_out * pred if residual else pred
            traj[:, t + 1] = u_curr
    elapsed = time.perf_counter() - t_start
    return traj, {"Elapsed": elapsed}
