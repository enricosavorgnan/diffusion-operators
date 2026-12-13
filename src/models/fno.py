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
        self.L = x_max - x_min

        # Periodic correction flag
        self.periodic = params["do_periodic"]
        self.padding = 0 if self.periodic else params["padding"]
        coord_dim = 2 if self.periodic else 1

        # Lifting layer P
        self.lift = nn.Conv1d(self.in_channels + coord_dim + self.number_system_params, self.width, kernel_size=1)

        # Fourier layers
        self.convs = nn.ModuleList([SpectralConv1d(self.width, self.width, self.modes) for _ in range(self.fourier_layers)])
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
            if self.periodic: x_norm = torch.arange(M, device=self.device, dtype=torch.float64) / M
            else: x_norm = torch.linspace(0.0, 1.0, M, device=self.device, dtype=torch.float64)
        else: x_norm = (x_grid.to(device=self.device, dtype=torch.float64).reshape(-1) - self.x_min) / self.L
        x_norm = x_norm.view(1, 1, M).expand(B, 1, M)

        if not self.periodic: return x_norm
        angles = 2.0 * math.pi * x_norm
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)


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
        if x.ndim == 2: x = x.unsqueeze(1)
        B, _, M = x.shape

        # Assemble input channels
        features = [x, self._coord_features(B, M, x.device, x.dtype, x_grid)]
        if param is not None:
            p = param.to(device=x.device, dtype=x.dtype).reshape(B, -1, 1).expand(B, -1, M)
            features.append(p)

        # Lift
        v = self.lift(torch.cat(feats, dim=1))

        # Pad non-periodic domains before FFT so boundary discontinuity does not wrap around
        if self.padding > 0:
            v = F.pad(v, (0, self.padding))

        # Apply Fourier layers
        for idx, (conv, skip) in enumerate(zip(self.convs, self.skips)):
            v_next = conv(v) + skip(v)
            v = self.activation(v_next) if idx < self.n_layers - 1 else v_next

        # Crop to original domain
        if self.padding > 0:
            v = v[..., :-self.padding]

        # Project
        out = self.project(v)
        return out.squeeze(1) if (x.ndim == 2 and self.out_channels == 1) else out

    def predict_step(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Uniform single-step interface shared with DeepONetwork and PDERefiner."""
        return self(x, cond)
