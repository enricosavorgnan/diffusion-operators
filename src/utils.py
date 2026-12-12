"""Various utils for the project"""
import scipy.sparse.linalg as spla

class MatrixInverse:
    def __init__(self, M):
        self._solve = spla.splu(M).solve

    def __matmul__(self, v):
        return self._solve(v)
