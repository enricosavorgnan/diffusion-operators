"""This file contains the general System class, parent of all the systems implemented"""
import torch.nn as nn


class System(nn.Module):

    def __init__(self, *args, **kwargs):
        super().__init__()
        pass

    def fem_stuff(self):
        pass