# Laptop development environment

The [Dockerfile](../../Dockerfile) builds an Ubuntu 24.04 image with Python 3, pip, venv, build tools, and Git. [Compose](../../compose.yaml) builds it as `football_heatmap:dev`, mounts the repository at `/workspace`, and requests all available GPUs.

## Build and verify

Use Docker with Compose support for the service's `gpus` setting. For NVIDIA GPU access, the Docker host needs a working NVIDIA driver and NVIDIA Container Toolkit configured for Docker.

From the repository root:

```bash
docker compose config
docker compose run --build --rm football_heatmap
```

Inside the container:

```bash
python3 --version
python3 -m pip --version
nvidia-smi
```

On an NVIDIA host, `nvidia-smi` checks that the container can see the GPU and driver. CUDA inference verification requires a CUDA-enabled framework in the container. Once a GPU-enabled PyTorch build is selected and installed, check it with:

```bash
python3 -c 'import torch; print(torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

## Application dependencies

The image currently provides the base development tools. Versions for PyTorch/CUDA, YOLO, ByteTrack, and the dashboard dependencies are pending. For local Python experiments, use a virtual environment and activate it before installing packages:

```bash
python3 -m venv /tmp/football-heatmap-venv
source /tmp/football-heatmap-venv/bin/activate
```

This environment lasts for the lifetime of the development container.
