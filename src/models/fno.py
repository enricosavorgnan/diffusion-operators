"""1D Fourier Neural Operator (FNO) with resolution-invariant FFT and periodic/Dirichlet handling."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F



class SpectralConv1d(nn.Module):
    """1D Fourier integral layer, keeping only modes {0, ..., K_max-1}"""

    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1.0 / (in_channels * out_channels)
        # Separate real/imag weights
        self.weights_re = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))
        self.weights_im = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))


    def forward(self, v: torch.Tensor) -> torch.Tensor:
        """v: (B, in_channels, M) -> (B, out_channels, M) via norm='forward' FFT."""
        B, _, M = v.shape

        # norm='forward' divides by M so Fourier amplitudes are invariant to grid resolution M
        v_ft = torch.fft.rfft(v, dim=-1, norm="forward")            # (B, in_ch, M//2 + 1)
        out_ft = torch.zeros(B, self.out_channels, M//2 +1, dtype=torch.cfloat, device=v.device)

        k_use = min(self.modes, v_ft.shape[-1])
        R = torch.complex(self.weights_re[:, :, :k_use], self.weights_im[:, :, :k_use])
        out_ft[:, :, :k_use] = torch.einsum("bik,iok->bok", v_ft[:, :, :k_use], R)

        # Enforce conjugate symmetry, guaranteeing a real output
        return torch.fft.irfft(out_ft, n=M, dim=-1, norm="forward")



class FourierNeuralOperator(nn.Module):
    """
    1D FNO: Q ° L_L ° ... ° L_1 ° P, where each layer L_l(v) = sigma(SpectralConv(v) + W_l v).
    - Resolution-independent: accepts any spatial grid size M at inference (zero-shot super-res).
    - Handles periodic domains (KS: periodic=True, sin/cos coords, no padding) and
      non-periodic domains (Dirichlet Burgers: periodic=False, linear coord, optional zero padding).
    - Supports multi-channel inputs (in_channels=2 for PDE-Refiner) and scalar conditioning `cond`.
    """

    def __init__(self, params: dict):
        super().__init__()

        # Model parameters
        self.device = params["device"]
        self.in_channels = params["in_channels"]
        self.out_channels = params["out_channels"]
        self.number_system_params = params["number_system_params"]
        self.width = params["width"]
        self.fourier_modes = params["fourier_number_modes"]
        self.fourier_layers = params["fourier_number_layers"]

        # Domain parameters
        self.x_min, self.x_max = params["domain"]
        self.L = self.x_max - self.x_min

        # Periodic correction flag
        self.periodic = params["do_periodic"]
        self.padding = 0 if self.periodic else params["padding"]
        coord_dim = 2 if self.periodic else 1

        # Lifting layer P (conditioning is injected per layer via FiLM)
        self.lift = nn.Conv1d(self.in_channels + coord_dim, self.width, kernel_size=1)

        # Sinusoidal conditioning embedding + per-layer FiLM for PDE params and refiner step k
        if self.number_system_params > 0:
            n_freqs = int(params.get("cond_encoding_size", 8))
            self.register_buffer("cond_freqs", torch.exp(torch.linspace(math.log(0.05), math.log(20.0), n_freqs)))
            cond_in = self.number_system_params * (1 + 2 * n_freqs)
            cond_dim = max(64, self.width * 2)
            self.cond_mlp = nn.Sequential(nn.Linear(cond_in, cond_dim), nn.GELU(), nn.Linear(cond_dim, cond_dim))
            self.film_layers = nn.ModuleList([nn.Linear(cond_dim, 2 * self.width) for _ in range(self.fourier_layers)])
        else:
            self.register_buffer("cond_freqs", None)
            self.cond_mlp = None
            self.film_layers = None

        # Fourier layers
        self.convs = nn.ModuleList([SpectralConv1d(self.width, self.width, self.fourier_modes) for _ in range(self.fourier_layers)])
        self.skips = nn.ModuleList([nn.Conv1d(self.width, self.width, kernel_size=1) for _ in range(self.fourier_layers)])
        self.activation = nn.GELU()

        # Projection head Q
        self.project = nn.Sequential(nn.Conv1d(self.width, 2 * self.width, kernel_size=1),
                                  nn.GELU(),
                                  nn.Conv1d(2 * self.width, self.out_channels, kernel_size=1))


    def _coord_features(self,
                        B: int,     # Batch
                        M: int,     # Mesh size
                        x_grid: torch.Tensor | None = None) -> torch.Tensor:
        """Build spatial coordinate channels of shape (B, 2, M) if periodic else (B, 1, M)."""
        if x_grid is None:
            if self.periodic: x_norm = torch.arange(M, device=self.device, dtype=torch.float32) / M
            else: x_norm = torch.linspace(0.0, 1.0, M, device=self.device, dtype=torch.float32)
        else: x_norm = (x_grid.to(device=self.device, dtype=torch.float32).reshape(-1) - self.x_min) / self.L
        x_norm = x_norm.view(1, 1, M).expand(B, 1, M)

        if not self.periodic: return x_norm
        angles = 2.0 * math.pi * x_norm
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)


    def _embed_cond(self, param: torch.Tensor | None, B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if self.cond_mlp is None:
            return None
        p = torch.zeros(B, self.number_system_params, device=device, dtype=dtype) if param is None else param.to(device=device, dtype=dtype).reshape(B, -1)
        angles = p.unsqueeze(-1) * self.cond_freqs.to(device=device, dtype=dtype).view(1, 1, -1)
        feat = torch.cat([p.unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1).reshape(B, -1)
        return self.cond_mlp(feat)


    def forward(self,
                x: torch.Tensor,
                param: torch.Tensor | None = None,
                x_grid: torch.Tensor | None = None
                ) -> torch.Tensor:
        """
        Args:
            x:      (B, in_channels, M) or (B, M) input field(s) on a uniform grid of size M
            cond:   (B, cond_dim) optional physical/refiner conditioning
            x_grid: (M,) optional physical grid coordinates
        Returns:
            (B, out_channels, M) if x is 3D, or (B, M) if x is 2D and out_channels == 1.
        """
        was_2d = x.ndim == 2
        if was_2d: x = x.unsqueeze(1)
        B, _, M = x.shape

        # Assemble input channels and FiLM conditioning
        coords = self._coord_features(B, M, x_grid).to(device=x.device, dtype=x.dtype)
        c_emb = self._embed_cond(param, B, x.device, x.dtype)

        # Lift
        v = self.lift(torch.cat([x, coords], dim=1))

        # Pad non-periodic domains before FFT so boundary discontinuity does not wrap around
        if self.padding > 0:
            v = F.pad(v, (0, self.padding))

        # Apply Fourier layers with per-layer FiLM modulation
        for idx, (conv, skip) in enumerate(zip(self.convs, self.skips)):
            v_next = conv(v) + skip(v)
            if c_emb is not None:
                gamma, beta = self.film_layers[idx](F.gelu(c_emb)).chunk(2, dim=-1)
                v_next = (1.0 + gamma.unsqueeze(-1)) * v_next + beta.unsqueeze(-1)
            v = self.activation(v_next) if idx < self.fourier_layers - 1 else v_next

        # Crop to original domain
        if self.padding > 0:
            v = v[..., :-self.padding]

        # Project
        out = self.project(v)
        return out.squeeze(1) if (was_2d and self.out_channels == 1) else out

    def predict_step(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Uniform single-step interface shared with DeepONetwork and PDERefiner."""
        return self(x, cond)
