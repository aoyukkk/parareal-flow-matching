from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MPIContext:
    comm: object
    rank: int
    world_size: int
    MPI: object


def mpi_is_available() -> bool:
    try:
        import mpi4py  # noqa: F401

        return True
    except Exception:
        return False


def get_mpi_context() -> MPIContext | None:
    if not mpi_is_available():
        return None
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    return MPIContext(comm=comm, rank=comm.Get_rank(), world_size=comm.Get_size(), MPI=MPI)