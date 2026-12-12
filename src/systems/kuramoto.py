"""Kuramoto-Sivashinsky implementation"""
from src.models import *
from src.solvers import FEM_1D
from src.systems.abstract import System


class KuramotoSystem(System):

    def __init__(self, params, *args, **kwargs):
        super().__init__(params, *args, **kwargs)

    def _get_rhs_equation(self):
        pass

    def get_initial_condition(self):
        pass

    def get_params(self):
        pass

    def solve(self, u0, params):
        pass