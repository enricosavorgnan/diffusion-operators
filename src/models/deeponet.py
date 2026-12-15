"""DeepONet (Branch-Trunk Neural Operator) with optional periodic Fourier trunk encoding."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F



class DeepONetwork(nn.Module):
    """
    1D DeepONet.
    Supports both Dirichlet (for Burgers) and periodic (for Kuramoto) domains.
    """

    def __init__(self, params: dict, x_grid: torch.Tensor | None = None):
        super().__init__()
        # Model
        self.in_channels = params["in_channels"]
        self.number_system_params = params["number_system_params"]
        self.number_basis_functions = params["number_basis_functions"]
        self.branch_number_points = int(params["branch_number_points"])
        branch_hidden_dim = params["branch_hidden_dim"]
        branch_output_dim = params["branch_output_dim"]
        trunk_hidden_dim = params["trunk_hidden_dim"]
        trunk_output_dim = params["trunk_output_dim"]

        # Domain
        self.x_min, self.x_max = params["domain"]
        self.L = self.x_max - self.x_min

        # Periodic correction flag
        self.periodic = params["do_periodic"]
        self.n_fourier = params["n_fourier"]

        # Fixed integer frequencies 2*pi*k guarantee periodicity in L
        if self.periodic:
            freqs = 2.0 * math.pi * torch.arange(1, self.n_fourier + 1, dtype=torch.float32)
            self.register_buffer("freqs", freqs)
            trunk_in_dim = 2 * self.n_fourier
        else:
            self.register_buffer("freqs", None)
            trunk_in_dim = 1

        # Cache default evaluation Trunk grid (endpoint=False on periodic grids to match PseudoSpectral)
        if x_grid is None:
            if self.periodic:
                grid = self.x_min + torch.arange(self.branch_number_points, dtype=torch.float32) * (self.L / self.branch_number_points)
            else:
                grid = torch.linspace(self.x_min, self.x_max, self.branch_number_points, dtype=torch.float32)
        else:
            grid = torch.as_tensor(x_grid, dtype=torch.float32).reshape(-1)
        self.register_buffer("default_psi", grid)

        # Branch Net (conditioning is injected per hidden layer via FiLM)
        branch_in_dim = self.in_channels * self.branch_number_points
        dims = [branch_in_dim] + list(branch_hidden_dim) + [branch_output_dim]
        self.branch_layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

        # Sinusoidal conditioning embedding + per-layer FiLM for PDE params and refiner step k
        if self.number_system_params > 0:
            n_freqs = int(params.get("cond_encoding_size", 8))
            self.register_buffer("cond_freqs", torch.exp(torch.linspace(math.log(0.05), math.log(20.0), n_freqs)))
            cond_in = self.number_system_params * (1 + 2 * n_freqs)
            cond_dim = max(64, branch_hidden_dim[0])
            self.cond_mlp = nn.Sequential(nn.Linear(cond_in, cond_dim), nn.GELU(), nn.Linear(cond_dim, cond_dim))
            self.film_layers = nn.ModuleList([nn.Linear(cond_dim, 2 * h_dim) for h_dim in branch_hidden_dim])
        else:
            self.register_buffer("cond_freqs", None)
            self.cond_mlp = None
            self.film_layers = None

        # Trunk Net
        layers = [nn.Linear(trunk_in_dim, trunk_hidden_dim[0]), nn.GELU()]
        for i in range(len(trunk_hidden_dim) - 1):
            layers += [nn.Linear(trunk_hidden_dim[i], trunk_hidden_dim[i + 1]), nn.GELU()]
        layers.append(nn.Linear(trunk_hidden_dim[-1], trunk_output_dim))
        self.trunk = nn.Sequential(*layers)

        # Bias parameter
        self.bias = nn.Parameter(torch.zeros(1))


    def _encode_coords(self, psi: torch.Tensor) -> torch.Tensor:
        """Normalize psi to [0, 1]; apply periodic Fourier embedding when periodic=True."""
        psi_norm = ((psi.reshape(-1, 1) - self.x_min) / self.L).to(device=self.bias.device, dtype=self.bias.dtype)
        if not self.periodic: return psi_norm                                         # (q, 1)
        angles = psi_norm * self.freqs.view(1, -1)                  # (q, n_fourier)
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)  # (q, 2 * n_fourier)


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
                psi: torch.Tensor | None = None
                ) -> torch.Tensor:
        """
        Args:
            x:    (B, in_channels, m_sensors) or (B, m_sensors) input field(s)
            cond: (B, cond_dim) optional physical/refiner conditioning
            psi:  (q,) optional arbitrary query coordinates (defaults to self.default_psi)
        Returns:
            (B, 1, q) if x is 3D, or (B, q) if x is 2D.
        """
        B = x.shape[0]
        h = x.reshape(B, -1)                                        # (B, in_channels * m_sensors)
        c_emb = self._embed_cond(param, B, x.device, x.dtype)

        for idx, lin in enumerate(self.branch_layers[:-1]):
            h = lin(h)
            if c_emb is not None:
                gamma, beta = self.film_layers[idx](F.gelu(c_emb)).chunk(2, dim=-1)
                h = (1.0 + gamma) * h + beta
            h = F.gelu(h)
        b = self.branch_layers[-1](h)                               # (B, p_basis)

        coords = self.default_psi if psi is None else psi
        t = self.trunk(self._encode_coords(coords))                 # (q, p_basis)

        out = torch.einsum("bp,qp->bq", b, t) + self.bias           # (B, q)
        return out if x.ndim == 2 else out.unsqueeze(1)                  # (B, 1, q)


    def predict_step(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Uniform single-step interface shared with PDERefiner for src/train.py."""
        return self(x, cond)
