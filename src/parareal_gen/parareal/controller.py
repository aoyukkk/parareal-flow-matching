from __future__ import annotations

from dataclasses import dataclass

import torch

from .convergence import relative_l2_error
from .state import PararealResult


class SerialFineScheduler:
    def evaluate_segments(self, vector_field, fine_operator, time_grid: torch.Tensor, states: list[torch.Tensor]) -> list[torch.Tensor]:
        outputs = []
        for index, y_start in enumerate(states):
            outputs.append(
                fine_operator(
                    vector_field,
                    float(time_grid[index].item()),
                    float(time_grid[index + 1].item()),
                    y_start,
                )
            )
        return outputs


@dataclass
class PararealSolver:
    coarse_operator: object
    fine_operator: object
    T: float
    N: int
    K: int
    tol: float = 1.0e-4
    scheduler: object | None = None

    def _build_time_grid(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.linspace(0.0, self.T, steps=self.N + 1, device=device, dtype=dtype)

    def _initial_coarse_trajectory(self, vector_field, y_0: torch.Tensor, time_grid: torch.Tensor) -> torch.Tensor:
        states = [y_0]
        current = y_0
        for index in range(self.N):
            current = self.coarse_operator(
                vector_field,
                float(time_grid[index].item()),
                float(time_grid[index + 1].item()),
                current,
            )
            states.append(current)
        return torch.stack(states, dim=0)

    def solve(self, vector_field, y_0: torch.Tensor) -> PararealResult:
        scheduler = self.scheduler or SerialFineScheduler()
        time_grid = self._build_time_grid(y_0.device, y_0.dtype)
        iterates = [self._initial_coarse_trajectory(vector_field, y_0, time_grid)]
        errors: list[float] = []
        converged = False

        for iteration_index in range(self.K):
            previous = iterates[-1]
            fine_outputs = scheduler.evaluate_segments(vector_field, self.fine_operator, time_grid, list(previous[:-1]))
            new_states = [y_0]
            for segment_index in range(self.N):
                coarse_new = self.coarse_operator(
                    vector_field,
                    float(time_grid[segment_index].item()),
                    float(time_grid[segment_index + 1].item()),
                    new_states[segment_index],
                )
                coarse_previous = self.coarse_operator(
                    vector_field,
                    float(time_grid[segment_index].item()),
                    float(time_grid[segment_index + 1].item()),
                    previous[segment_index],
                )
                corrected = coarse_new + fine_outputs[segment_index] - coarse_previous
                new_states.append(corrected)

            new_trajectory = torch.stack(new_states, dim=0)
            endpoint_error = relative_l2_error(previous[-1], new_trajectory[-1])
            errors.append(endpoint_error)
            iterates.append(new_trajectory)
            if endpoint_error <= self.tol:
                converged = True
                break

        return PararealResult(
            time_grid=time_grid,
            iterates=iterates,
            errors=errors,
            converged=converged,
            iterations_completed=len(iterates) - 1,
        )