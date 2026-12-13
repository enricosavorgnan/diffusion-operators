"""DeepONet (Branch-Trunk Neural Operator) with optional periodic Fourier trunk encoding."""
import math
import torch
import torch.nn as nn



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
        self.L = x_max - x_min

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

        # Cache default evaluation Trunk grid
        if x_grid is None:
            grid = torch.linspace(self.x_min, self.x_max, self.branch_number_points, dtype=torch.float32)
        else:
            grid = torch.as_tensor(x_grid, dtype=torch.float32).reshape(-1)
        self.register_buffer("default_psi", grid)

        # Branch Net
        branch_in_dim = self.in_channels * self.branch_number_points + self.number_system_params
        layers = [nn.Linear(branch_in_dim, branch_hidden_dim[0]), nn.GELU()]
        for i in range(depth - 1):
            layers += [nn.Linear(branch_hidden_dim[i+1], branch_hidden_dim[i+2]), nn.GELU()]
        layers.append(nn.Linear(branch_hidden_dim[-1], branch_output_dim))
        self.branch = nn.Sequential(*layers)

        # Trunk Net
        layers = [nn.Linear(trunk_in_dim, trunk_hidden_dim[0]), nn.GELU()]
        for i in range(depth - 1):
            layers += [nn.Linear(trunk_hidden_dim[i + 1], trunk_hidden_dim[i + 2]), nn.GELU()]
        layers.append(nn.Linear(trunk_hidden_dim[-1], trunk_output_dim))
        self.trunk = nn.Sequential(*layers)

        # Bias parameter
        self.bias = nn.Parameter(torch.zeros(1))


    def _encode_coords(self, psi: torch.Tensor) -> torch.Tensor:
        """Normalize psi to [0, 1]; apply periodic Fourier embedding when periodic=True."""
        psi_norm = ((psi.reshape(-1, 1) - self.x_min) / self.L).to(evice=self.bias.device, dtype=self.bias.dtype)
        if not self.periodic: return psi_norm                                         # (q, 1)
        angles = psi_norm * self.freqs.view(1, -1)                  # (q, n_fourier)
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)  # (q, 2 * n_fourier)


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
        branch_in = x.reshape(B, -1)                                # (B, in_channels * m_sensors)

        if param is not None:
            branch_in = torch.cat([branch_in, param.reshape(B, -1)], dim=-1)

        coords = self.default_psi if psi is None else psi
        b = self.branch(branch_in)                                  # (B, p_basis)
        t = self.trunk(self._encode_coords(coords))                 # (q, p_basis)

        out = torch.einsum("bp,qp->bq", b, t) + self.bias           # (B, q)
        return out if x.ndim == 2 else out.unsqueeze(1)                  # (B, 1, q)


    def predict_step(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Uniform single-step interface shared with PDERefiner for src/train.py."""
        return self(x, cond)
