from abc import ABC, abstractmethod
import numpy as np

# Abstract class
class System(ABC):

    def __init__(self, params: dict, *args, **kwargs):
        self.params = params
        np.random.seed(self.params.get("seed", 42))

    @abstractmethod
    def _get_weak_form_rhs(self):
        pass

    @abstractmethod
    def _get_rhs_equation(self):
        pass

    @abstractmethod
    def get_initial_condition(self):
        pass

    @abstractmethod
    def get_params(self):
        pass

    @abstractmethod
    def solve_exact(self, u0, peclet):
        pass