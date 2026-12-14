"""PDE-Refiner wrapper (Lippe et al., NeurIPS 2023) for any 1D neural operator backbone."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RefinerSchedule(nn.Module):
    """
    Exponentially decaying noise schedule for PDE-Refiner.
    Indexing convention:
      - k = 0:      initial prediction step (sigma_0 = 1.0, pure noise in v_pred)
      - k = 1..K:   refinement steps with sigma_k = (min_noise_variance)^(k / (2K))
      - k = K:      finest step with variance sigma_K^2 = min_noise_variance
    In DDPM reverse-time convention, scheduler step s = K - k runs s = K -> 0.
    """

    def __init__(self, number_steps: int = 3, min_noise_variance: float = 2e-7):
        super().__init__()
        self.number_steps = int(number_steps)
        self.min_noise_variance = float(min_noise_variance)
        K, var_min = self.number_steps, self.min_noise_variance

        # Denoising standard deviations
        k_idx = torch.arange(K + 1, dtype=torch.float64)
        sigmas = torch.ones(K + 1, dtype=torch.float64)
        if K > 0: sigmas[1:] = var_min ** (k_idx[1:] / (2.0 * K))

        # DDPM variance schedule
        s_idx = torch.arange(K + 1, dtype=torch.float64)
        betas = var_min ** ((K - s_idx) / max(1, K))
        if K == 0:
            betas[0] = 1.0
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        one_minus_alphas_cumprod = 1.0 - alphas_cumprod

        self.register_buffer("sigmas", sigmas.to(torch.float32))
        self.register_buffer("betas", betas.to(torch.float32))
        self.register_buffer("alphas", alphas.to(torch.float32))
        self.register_buffer("alphas_cumprod", alphas_cumprod.to(torch.float32))
        self.register_buffer("one_minus_alphas_cumprod", one_minus_alphas_cumprod.to(torch.float32))

    @staticmethod
    def _gather(table: torch.Tensor, idx: torch.Tensor, ndim: int) -> torch.Tensor:
        """Index a 1D schedule buffer and reshape to (B, 1, ..., 1) for broadcasting."""
        vals = table[idx]
        return vals.view(vals.shape[0], *([1] * (ndim - 1)))

    def sigma(self, k: torch.Tensor, ndim: int) -> torch.Tensor:
        return self._gather(self.sigmas, k, ndim)

    def add_noise_vpred(self, target: torch.Tensor, eps: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Forward DDPM noising at given step k (s = K - k): sqrt(ab) * u + sqrt(1 - ab) * eps."""
        s = self.number_steps - k
        ab = self._gather(self.alphas_cumprod, s, target.ndim)
        om_ab = self._gather(self.one_minus_alphas_cumprod, s, target.ndim)
        return torch.sqrt(ab) * target + torch.sqrt(om_ab) * eps

    def v_target(self, target: torch.Tensor, eps: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """V-prediction target: v_k = sqrt(ab) * eps - sqrt(1 - ab) * u."""
        s = self.number_steps - k
        ab = self._gather(self.alphas_cumprod, s, target.ndim)
        om_ab = self._gather(self.one_minus_alphas_cumprod, s, target.ndim)
        return torch.sqrt(ab) * eps - torch.sqrt(om_ab) * target

    def ddpm_step(self, y_noisy: torch.Tensor, v_pred: torch.Tensor, k: torch.Tensor, return_u_hat: bool = False):
        """One reverse DDPM step from refinement index k -> k + 1 (s -> s - 1)."""
        B = y_noisy.shape[0]
        s = self.number_steps - k
        s_prev = torch.clamp(s - 1, min=0)

        ab_s = self._gather(self.alphas_cumprod, s, y_noisy.ndim)
        om_ab_s = self._gather(self.one_minus_alphas_cumprod, s, y_noisy.ndim)
        ab_previous = self._gather(self.alphas_cumprod, s_prev, y_noisy.ndim)
        om_ab_previous = self._gather(self.one_minus_alphas_cumprod, s_prev, y_noisy.ndim)
        beta_s = self._gather(self.betas, s, y_noisy.ndim)
        alpha_s = self._gather(self.alphas, s, y_noisy.ndim)

        # Recover clean estimate u_hat directly from v_pred (safe at k=0 where alpha_K = 0)
        u_hat = torch.sqrt(ab_s) * y_noisy - torch.sqrt(om_ab_s) * v_pred

        # DDPM posterior mean and variance for stepping from s -> s - 1
        mu = (torch.sqrt(ab_previous) * beta_s / om_ab_s) * u_hat + (torch.sqrt(alpha_s) * om_ab_previous / om_ab_s) * y_noisy
        var = torch.clamp((om_ab_previous / om_ab_s) * beta_s, min=0.0)
        y_prev = mu + torch.sqrt(var) * torch.randn_like(y_noisy)

        # On the final step k == K (s == 0), return the clean denoised estimate u_hat directly
        is_final = (k == self.number_steps).view(B, *([1] * (y_noisy.ndim - 1)))
        y_next = torch.where(is_final, u_hat, y_prev)
        return (y_next, u_hat) if return_u_hat else y_next


class PDERefiner(nn.Module):
    """
    Single-stage PDE-Refiner wrapper around Neural Operators backbone
    Modes:
      - "v_pred":   DDPM v-prediction formulation
      - "explicit": Explicit MSE (k=0) + Gaussian denoising (k>=1)
    """

    is_refiner = True

    def __init__(self, backbone: nn.Module, params: dict):
        super().__init__()
        self.backbone = backbone
        self.mode = params["mode"]

        number_refinement_steps = params["number_refinement_steps"]
        min_noise_variance = params["min_noise_variance"]
        self.schedule = RefinerSchedule(number_steps=number_refinement_steps, min_noise_variance=min_noise_variance)


    def _call_backbone(self,
                       u_candidate: torch.Tensor,
                       u_prev: torch.Tensor,
                       k: torch.Tensor,
                       param: torch.Tensor | None = None
                       ) -> torch.Tensor:

        x_input = torch.cat([u_candidate, u_prev], dim=1)
        k_norm = (k.to(device=u_prev.device, dtype=u_prev.dtype) / max(1, self.schedule.number_steps)).view(-1, 1)

        if param is None: param_input = k_norm
        else: param_input = torch.cat([param.to(device=u_prev.device, dtype=u_prev.dtype), k_norm], dim=-1)

        return self.backbone(x_input, param_input)


    def compute_loss(self,
                     target: torch.Tensor,
                     u_prev: torch.Tensor,
                     param: torch.Tensor | None = None,
                     k: torch.Tensor | None = None
                     ) -> torch.Tensor:
        """Training Loss"""
        B = target.shape[0]
        if k is None:
            k = torch.randint(0, self.schedule.number_steps + 1, (B,), device=target.device)
        eps = torch.randn_like(target)

        if self.mode == "explicit":
            sigma_k = self.schedule.sigma(k, target.ndim).to(dtype=target.dtype)
            is_zero = (k == 0).view(B, *([1] * (target.ndim - 1)))
            # k == 0: zero candidate -> predict clean target; k >= 1: noisy target -> predict eps
            u_in = torch.where(is_zero, torch.zeros_like(target), target + sigma_k * eps)
            supervised_target = torch.where(is_zero, target, eps)
        else:
            # Unified v-prediction smoothly interpolates clean prediction (k=0) -> noise (k>=1)
            u_in = self.schedule.add_noise_vpred(target, eps, k)
            supervised_target = self.schedule.v_target(target, eps, k)

        pred = self._call_backbone(u_in, u_prev, k, param)
        return F.mse_loss(pred, supervised_target)

    @torch.no_grad()
    def predict_step(self, u_prev: torch.Tensor, param: torch.Tensor | None = None, return_intermediates: bool = False):
        """Iterative (K + 1)-step refinement for one physical time step."""
        B, K = u_prev.shape[0], self.schedule.number_steps
        device = u_prev.device
        intermediates = []

        if self.mode == "explicit":
            # Step k = 0: initial MSE prediction from zero candidate
            k0 = torch.zeros(B, dtype=torch.long, device=device)
            u_hat = self._call_backbone(torch.zeros_like(u_prev), u_prev, k0, param)
            if return_intermediates:
                intermediates.append(u_hat)

            # Steps k = 1..K: re-noise with decreasing sigma_k and denoise low-amplitude errors
            for step in range(1, K + 1):
                ks = torch.full((B,), step, dtype=torch.long, device=device)
                sigma_k = self.schedule.sigma(ks, u_prev.ndim).to(dtype=u_prev.dtype)
                u_noisy = u_hat + sigma_k * torch.randn_like(u_prev)
                eps_hat = self._call_backbone(u_noisy, u_prev, ks, param)
                u_hat = u_noisy - sigma_k * eps_hat
                if return_intermediates:
                    intermediates.append(u_hat)
            return (u_hat, intermediates) if return_intermediates else u_hat

        # v_pred DDPM reverse chain: start from pure Gaussian noise y_0 ~ N(0, I)
        y = torch.randn_like(u_prev)
        for step in range(0, K + 1):
            ks = torch.full((B,), step, dtype=torch.long, device=device)
            v_pred = self._call_backbone(y, u_prev, ks, param)
            if return_intermediates:
                y, u_hat = self.schedule.ddpm_step(y, v_pred, ks, return_u_hat=True)
                intermediates.append(u_hat)
            else:
                y = self.schedule.ddpm_step(y, v_pred, ks)
        return (y, intermediates) if return_intermediates else y


    def forward(self, u_prev: torch.Tensor, param: torch.Tensor | None = None) -> torch.Tensor:
        """Default inference forward passes through iterative refinement."""
        return self.predict_step(u_prev, param)

    @torch.no_grad()
    def rollout(self,
                u0: torch.Tensor,
                n_steps: int,
                cond: torch.Tensor | None = None,
                s_out: float = 1.0,
                residual: bool = True,
                n_samples: int = 1
                ) -> torch.Tensor:
        """Autoregressive rollout over `n_steps` physical steps"""
        def _single_rollout() -> torch.Tensor:
            B, C, M = u0.shape
            traj = torch.empty((B, n_steps + 1, C, M), device=u0.device, dtype=u0.dtype)
            traj[:, 0] = u0
            u_curr = u0
            for t in range(n_steps):
                pred = self.predict_step(u_curr, cond)
                u_curr = u_curr + s_out * pred if residual else pred
                traj[:, t + 1] = u_curr
            return traj

        if n_samples == 1:
            return _single_rollout()
        return torch.stack([_single_rollout() for _ in range(n_samples)], dim=0)
