"""Burgers Equation implementation"""

from src.models import System

class Burgers(System):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)