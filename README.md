# Parareal for Generative Sampling

This repository studies whether Parareal time parallelism can accelerate sampling for generative ODEs used in flow matching and diffusion-style pipelines.

The project contains two experiment tracks:

- A closed-form 2D Gaussian mixture model flow matching benchmark for fast algorithm validation.
- A lightweight CIFAR-10 flow matching baseline with a compact UNet velocity model.

## Storage Layout

Project-facing operations stay inside this repository. Large artifacts are redirected through the virtual folder [storage](storage):

- [storage/datasets](storage/datasets)
- [storage/checkpoints](storage/checkpoints)
- [storage/runs](storage/runs)
- [storage/cache](storage/cache)

The original target was `/data03`, but this server account does not currently have write access there. The active external data root is therefore set to `/data02/home/klz/parareal_store`. All path handling is centralized in [src/parareal_gen/utils/paths.py](src/parareal_gen/utils/paths.py).

## Main Components

- [src/parareal_gen/models/gmm2d.py](src/parareal_gen/models/gmm2d.py): closed-form GMM target and exact flow matching vector field.
- [src/parareal_gen/models/unet_adapter.py](src/parareal_gen/models/unet_adapter.py): compact CIFAR-10 velocity UNet.
- [src/parareal_gen/solvers](src/parareal_gen/solvers): Euler, Heun, coarse, and fine propagators.
- [src/parareal_gen/parareal/controller.py](src/parareal_gen/parareal/controller.py): Parareal solver controller.
- [src/parareal_gen/distributed](src/parareal_gen/distributed): MPI support and multiprocessing fallback.
- [src/parareal_gen/benchmarks](src/parareal_gen/benchmarks): timing, scaling, and error aggregation.
- [src/parareal_gen/reporting](src/parareal_gen/reporting): figure and LaTeX table export.
- [reports/main.tex](reports/main.tex): report template.

## Suggested Environment

Use the existing CUDA-enabled Python environment at `/data02/home/klz/conda_envs/machine` or create a new environment from [environment.yml](environment.yml).

## Typical Commands

Run the analytic GMM serial baseline:

```bash
/data02/home/klz/conda_envs/machine/bin/python scripts/run_serial_gmm.py --config configs/model/gmm2d_fm.yaml
```

Run the GMM Parareal benchmark with automatic device selection:

```bash
/data02/home/klz/conda_envs/machine/bin/python scripts/run_parareal_gmm.py --system configs/system/single_gpu_debug.yaml --model configs/model/gmm2d_fm.yaml --solver configs/solver/parareal_default.yaml
```

Launch an MPI experiment if `mpi4py` is installed:

```bash
bash scripts/launch_mpi.sh 4
```

Train the CIFAR-10 flow matching baseline:

```bash
/data02/home/klz/conda_envs/machine/bin/python scripts/train_cifar10_fm.py --config configs/model/cifar10_fm.yaml
```

Export figures and LaTeX tables:

```bash
/data02/home/klz/conda_envs/machine/bin/python scripts/make_figures.py
/data02/home/klz/conda_envs/machine/bin/python scripts/export_latex_tables.py
```
