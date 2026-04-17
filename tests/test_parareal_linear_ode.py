from __future__ import annotations

import torch

from parareal_gen.parareal import PararealSolver
from parareal_gen.parareal.convergence import trajectory_relative_error
from parareal_gen.solvers import CoarseOperator, FineOperator
from parareal_gen.solvers.coarse_operator import integrate_trajectory


def _stable_linear_field(_, y: torch.Tensor) -> torch.Tensor:
    return -0.5 * y


def test_parareal_converges_toward_fine_reference() -> None:
    y_0 = torch.tensor([[1.0, -1.0], [0.5, 2.0]], dtype=torch.float32)
    solver = PararealSolver(
        coarse_operator=CoarseOperator(method="euler", num_substeps=1),
        fine_operator=FineOperator(method="heun", num_substeps=4),
        T=1.0,
        N=4,
        K=4,
        tol=1.0e-8,
    )
    result = solver.solve(_stable_linear_field, y_0)

    reference_time_grid = torch.linspace(0.0, 1.0, steps=17)
    reference_trajectory = integrate_trajectory(_stable_linear_field, y_0, reference_time_grid, num_substeps=1, method="heun")
    assert result.iterations_completed >= 1
    assert result.errors[-1] <= result.errors[0]
    assert trajectory_relative_error(reference_trajectory[-1], result.final_trajectory[-1]) < 5.0e-3