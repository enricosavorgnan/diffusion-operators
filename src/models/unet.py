"""1D Modern U-Net with AdaGN conditioning and periodic/zero padding."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _num_groups(channels: int) -> int:
    return next(g for g in (8, 4, 2, 1) if channels % g == 0)


class ResBlock1d(nn.Module):
    """Residual 1D convolution block with GroupNorm and optional AdaGN conditioning."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, pad_mode: str):
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode=pad_mode)
        self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.cond_proj = nn.Linear(cond_dim, 2 * out_ch) if cond_dim > 0 else None
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1, padding_mode=pad_mode)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, c_emb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.norm2(h)
        if self.cond_proj is not None and c_emb is not None:
            gamma, beta = self.cond_proj(F.gelu(c_emb)).chunk(2, dim=-1)
            h = (1.0 + gamma.unsqueeze(-1)) * h + beta.unsqueeze(-1)
        return self.conv2(F.gelu(h)) + self.skip(x)


class UNet(nn.Module):
    """
    1D Modern U-Net surrogate supporting periodic (circular) and Dirichlet (zero) padding,
    sinusoidal parameter/refiner conditioning via AdaGN, and multi-channel inputs (e.g. PDE-Refiner).
    """

    def __init__(self, params: dict):
        super().__init__()
        self.in_channels = int(params["in_channels"])
        self.out_channels = int(params["out_channels"])
        self.number_system_params = int(params["number_system_params"])
        self.channels = [int(c) for c in params["channels"]]
        self.blocks_per_level = int(params.get("blocks_per_level", 2))
        self.periodic = bool(params["do_periodic"])
        pad_mode = "circular" if self.periodic else "zeros"

        # Sinusoidal MLP conditioning for PDE parameters and optional PDE-Refiner step k
        if self.number_system_params > 0:
            n_freqs = int(params.get("cond_encoding_size", 8))
            self.register_buffer("cond_freqs", torch.exp(torch.linspace(math.log(0.05), math.log(20.0), n_freqs)))
            cond_in = self.number_system_params * (1 + 2 * n_freqs)
            cond_dim = max(64, self.channels[0] * 4)
            self.cond_mlp = nn.Sequential(
                nn.Linear(cond_in, cond_dim),
                nn.GELU(),
                nn.Linear(cond_dim, cond_dim),
            )
        else:
            self.register_buffer("cond_freqs", None)
            cond_dim = 0
            self.cond_mlp = None

        self.stem = nn.Conv1d(self.in_channels, self.channels[0], kernel_size=3, padding=1, padding_mode=pad_mode)

        # Encoder
        num_down = len(self.channels) - 1
        self.encoder = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i in range(num_down):
            c = self.channels[i]
            self.encoder.append(nn.ModuleList([ResBlock1d(c, c, cond_dim, pad_mode) for _ in range(self.blocks_per_level)]))
            self.downs.append(nn.Conv1d(c, self.channels[i + 1], kernel_size=3, stride=2, padding=1, padding_mode=pad_mode))

        # Bottleneck
        c_bot = self.channels[-1]
        self.bottleneck = nn.ModuleList([ResBlock1d(c_bot, c_bot, cond_dim, pad_mode) for _ in range(self.blocks_per_level)])

        # Decoder: nearest interpolation + conv handles arbitrary grid sizes and avoids ConvTranspose circular-padding issues
        self.ups = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for i in reversed(range(num_down)):
            c_hi, c_lo = self.channels[i + 1], self.channels[i]
            self.ups.append(nn.Conv1d(c_hi, c_lo, kernel_size=3, padding=1, padding_mode=pad_mode))
            blocks = [ResBlock1d(2 * c_lo, c_lo, cond_dim, pad_mode)] + [
                ResBlock1d(c_lo, c_lo, cond_dim, pad_mode) for _ in range(self.blocks_per_level - 1)
            ]
            self.decoder.append(nn.ModuleList(blocks))

        self.head_norm = nn.GroupNorm(_num_groups(self.channels[0]), self.channels[0])
        self.head_conv = nn.Conv1d(self.channels[0], self.out_channels, kernel_size=3, padding=1, padding_mode=pad_mode)

    def _embed_cond(self, param: torch.Tensor | None, B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if self.cond_mlp is None:
            return None
        if param is None:
            p = torch.zeros(B, self.number_system_params, device=device, dtype=dtype)
        else:
            p = param.to(device=device, dtype=dtype).reshape(B, -1)
        angles = p.unsqueeze(-1) * self.cond_freqs.to(device=device, dtype=dtype).view(1, 1, -1)
        feat = torch.cat([p.unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1).reshape(B, -1)
        return self.cond_mlp(feat)

    def forward(self, x: torch.Tensor, param: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x:     (B, in_channels, M) or (B, M) input field(s)
            param: (B, cond_dim) optional physical/refiner conditioning
        Returns:
            (B, out_channels, M) if x is 3D, or (B, M) if x is 2D and out_channels == 1.
        """
        was_2d = x.ndim == 2
        if was_2d:
            x = x.unsqueeze(1)
        c_emb = self._embed_cond(param, x.shape[0], x.device, x.dtype)

        h = self.stem(x)
        skips = []
        for blocks, down in zip(self.encoder, self.downs):
            for blk in blocks:
                h = blk(h, c_emb)
            skips.append(h)
            h = down(h)

        for blk in self.bottleneck:
            h = blk(h, c_emb)

        for up, blocks in zip(self.ups, self.decoder):
            skip = skips.pop()
            h = up(F.interpolate(h, size=skip.shape[-1], mode="nearest"))
            h = torch.cat([h, skip], dim=1)
            for blk in blocks:
                h = blk(h, c_emb)

        out = self.head_conv(F.gelu(self.head_norm(h)))
        return out.squeeze(1) if (was_2d and self.out_channels == 1) else out

    def predict_step(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Uniform single-step interface shared with FNO, DeepONetwork, and PDERefiner."""
        return self(x, cond)
