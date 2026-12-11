"""Reduced-Order Model pipelines"""
import torch.nn as nn

class ROM:
    """Classic Linear ROM"""
    def __init__(self, *args, **kwargs):
        pass

    def _pod(self):
        pass

    def _greedy_sampling(self):
        pass

    def _galerkin_projection(self):
        pass

    def _discrete_empirical_interpolation_method(self):
        pass

    def forward(self):
        self._pod()
        self._greedy_sampling()
        self._galerkin_projection()
        self._discrete_empirical_interpolation_method()



class NIROM:
    """Non-Intrusive ROM"""
    def __init__(self, *args, **kwargs):
        pass


class QuadraticROM:
    """Quadratic Manifold ROM"""
    def __init__(self, *args, **kwargs):
        pass


class AutoencoderROM(nn.Module):
    """Autoencoder-based ROM"""
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        pass

