from __future__ import annotations

from dataclasses import dataclass

import torch

from parareal_gen.common.device import resolve_torch_device

from .collectives import SegmentResult, to_segment_result, to_segment_task
from .mpi_env import MPIContext


TASK_TAG = 11
RESULT_TAG = 12
STOP_TAG = 13


@dataclass
class MPIFineScheduler:
    mpi_context: MPIContext
    rank_gpu_map: dict[int, int | None]

    def _device_for_rank(self, rank: int) -> torch.device:
        return resolve_torch_device(self.rank_gpu_map.get(rank))

    def _execute_task(self, vector_field, fine_operator, task, rank: int) -> SegmentResult:
        device = self._device_for_rank(rank)
        y_start = torch.from_numpy(task.y_start_numpy).to(device=device)
        result = fine_operator(vector_field, task.t_start, task.t_end, y_start)
        return to_segment_result(task.index, result)

    def _execute_task_batch(self, vector_field, fine_operator, tasks: list, rank: int) -> list[SegmentResult]:
        return [self._execute_task(vector_field, fine_operator, task, rank) for task in tasks]

    def close(self) -> None:
        if self.mpi_context.rank != 0 or self.mpi_context.world_size <= 1:
            return
        comm = self.mpi_context.comm
        for worker in range(1, self.mpi_context.world_size):
            comm.send(None, dest=worker, tag=STOP_TAG)

    def worker_loop(self, vector_field, fine_operator) -> None:
        comm = self.mpi_context.comm
        status = self.mpi_context.MPI.Status()
        while True:
            task_batch = comm.recv(source=0, tag=self.mpi_context.MPI.ANY_TAG, status=status)
            if status.tag == STOP_TAG:
                break
            result_batch = self._execute_task_batch(vector_field, fine_operator, task_batch, self.mpi_context.rank)
            comm.send(result_batch, dest=0, tag=RESULT_TAG)

    def evaluate_segments(self, vector_field, fine_operator, time_grid: torch.Tensor, states: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.mpi_context.rank != 0:
            raise RuntimeError("MPIFineScheduler.evaluate_segments must be called on rank 0.")
        if self.mpi_context.world_size <= 1:
            return [
                fine_operator(vector_field, float(time_grid[index].item()), float(time_grid[index + 1].item()), state)
                for index, state in enumerate(states)
            ]

        comm = self.mpi_context.comm
        MPI = self.mpi_context.MPI
        workers = list(range(1, self.mpi_context.world_size))
        tasks = [
            to_segment_task(index, float(time_grid[index].item()), float(time_grid[index + 1].item()), state)
            for index, state in enumerate(states)
        ]
        results: list[torch.Tensor | None] = [None] * len(tasks)
        assignments: dict[int, list] = {rank: [] for rank in range(self.mpi_context.world_size)}
        for position, task in enumerate(tasks):
            assigned_rank = position % self.mpi_context.world_size
            assignments[assigned_rank].append(task)

        for worker in workers:
            if assignments[worker]:
                comm.send(assignments[worker], dest=worker, tag=TASK_TAG)

        local_results = self._execute_task_batch(vector_field, fine_operator, assignments[0], rank=0)
        for payload in local_results:
            results[payload.index] = torch.from_numpy(payload.y_end_numpy).to(states[0].device)

        pending_workers = {worker for worker in workers if assignments[worker]}
        while pending_workers:
            status = MPI.Status()
            payload_batch = comm.recv(source=MPI.ANY_SOURCE, tag=RESULT_TAG, status=status)
            worker = status.Get_source()
            for payload in payload_batch:
                results[payload.index] = torch.from_numpy(payload.y_end_numpy).to(states[0].device)
            pending_workers.remove(worker)

        if any(result is None for result in results):
            raise RuntimeError("MPI scheduler finished with missing segment results.")
        return [result for result in results if result is not None]