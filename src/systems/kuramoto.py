"""Kuramoto-Sivashinsky implementation"""
from src.models import System


class Kuramoto(System):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)