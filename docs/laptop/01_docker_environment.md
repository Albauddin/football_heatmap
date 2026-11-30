# M1 GPU-accelerated Docker environment

**Status** · Completed

## Development environment

The validation laptop was a Lenovo LOQ-15IRX9 with an Intel Core i7, 24 GB RAM, and an NVIDIA RTX 4060 Laptop GPU with 8 GB VRAM. It ran Windows 11 with WSL 2 and Docker Desktop. The container runs Ubuntu 24.04.

```mermaid
flowchart LR
    Host["Windows 11 host"] --> WSL["WSL 2 / Docker Desktop"]
    Host --> Driver["Windows NVIDIA driver"]
    Driver --> GPU["NVIDIA RTX 4060 Laptop GPU"]
    WSL --> Container
    Repo["Repository in WSL"] -->|Bind mount| Workspace
    subgraph Container["Ubuntu 24.04 container"]
        Workspace["/workspace"]
        Venv["Python virtual environment at /opt/venv<br/>PyTorch + CUDA 12.8"]
    end
    Venv -->|GPU access through WSL 2| Driver
```

| Component | Validated version |
| --- | --- |
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu128 |
| Torchvision | 0.26.0+cu128 |
| CUDA runtime | 12.8 |
| Ultralytics | 8.4.223 |
| OpenCV package (`opencv-python`) | 5.1.0.95 |
| NumPy | 2.5.4 |

## Engineering decisions

- Docker isolates the development environment and makes it repeatable. Compose mounts the repository at `/workspace` and requests GPU access with `gpus: all`. [Dockerfile](../../Dockerfile) · [Compose configuration](../../compose.yaml)
- The virtual environment respects Ubuntu's externally managed system Python (PEP 668). Its location at `/opt/venv` keeps installed dependencies separate from the source bind mount.
- The Dockerfile explicitly installs the CUDA 12.8 builds of PyTorch and Torchvision from the PyTorch CUDA wheel index. It installs `libgl1` and `libglib2.0-0t64` for OpenCV at runtime.
- The Dockerfile uses pinned versions and applies the laptop lock file as pip constraints in both install steps. These constraints improve reproducibility. The Ubuntu base image tag can move, and system package versions are unpinned. [Application requirements](../../requirements.txt) · [Laptop constraints](../../requirements.laptop.lock.txt)
- Model weights go in `models/`, input data in `data/`, and generated results in `outputs/`. Git and Docker ignore rules exclude large or generated artifacts from version control and the build context. [Git ignore rules](../../.gitignore) · [Docker ignore rules](../../.dockerignore)
- Future Raspberry Pi builds will share application source code and use platform-specific images and dependencies.

## Reproduce the environment

Use a Windows NVIDIA driver with WSL 2 GPU support, Docker Desktop with the WSL 2 backend and integration enabled for your distribution, and Docker Compose 2.30 or later. [Docker Desktop GPU support](https://docs.docker.com/desktop/features/gpu/) · [Compose GPU setting](https://docs.docker.com/reference/compose-file/container-spec/#gpus)

From the repository root in WSL, download the YOLO11n weights and sample image. Git excludes both assets, and the bind mount makes them available in Docker.

```bash
mkdir -p models data/samples
curl -fL -o models/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
curl -fL -o data/samples/bus.jpg https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg
```

Still in WSL, verify GPU visibility, build and start the container, then open a shell inside it.

```bash
nvidia-smi
docker compose up -d --build
docker exec -it football_heatmap_dev bash
```

Inside Docker, verify GPU visibility, CUDA availability, imports, and dependency consistency.

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
python -c "import cv2, numpy, ultralytics"
python -m pip check
```

PyTorch should print `True`, the imports should succeed, and pip should report no broken requirements.

Run the person detection test inside Docker from `/workspace`.

```bash
yolo predict \
    model=models/yolo11n.pt \
    source=data/samples/bus.jpg \
    device=0 \
    imgsz=640 \
    classes=0 \
    project=outputs/predictions \
    name=environment_test
```

On the first run, the annotated image is saved to `outputs/predictions/environment_test/bus.jpg` in the repository.

## Validation results

- The NVIDIA GPU was accessible from WSL and Docker, and PyTorch reported CUDA availability.
- OpenCV, NumPy, and Ultralytics imported successfully, and `pip check` passed.
- YOLO11n detected people in the sample image on GPU 0. The final environment rebuild and inference test both passed.
