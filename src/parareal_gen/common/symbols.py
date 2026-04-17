from dataclasses import dataclass


@dataclass(frozen=True)
class SolverSymbols:
    T: float = 1.0
    N: int = 8
    K: int = 4
    delta_T: float = 0.125
    delta_t: float = 0.015625
    tol: float = 1.0e-4


DEFAULT_SYMBOLS = SolverSymbols()