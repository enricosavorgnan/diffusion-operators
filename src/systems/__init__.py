"""This file contains the general System class, parent of all the systems implemented"""
from .abstract import System
from .advection import AdvectionSystem
from .burgers import BurgersSystem
from .kuramoto import KuramotoSystem
from .kdv import KdvSystem

# Export interface
__all__ = ['System', 'AdvectionSystem', 'BurgersSystem', 'KuramotoSystem', 'KdvSystem']

