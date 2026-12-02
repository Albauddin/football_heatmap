# Football Heatmap

Football Heatmap is a work-in-progress computer vision project that aims to show where players spend time on a football pitch using live or recorded camera footage. The goal is to run the system on a portable Raspberry Pi and view the results from a tablet on the local network.

## System architecture and methodology

The planned pipeline is camera capture → YOLO person detection → ByteTrack multi-object tracking → homography and pitch projection → heatmap generation → local dashboard. The homography will map tracked positions from the camera view onto the pitch plane so that heatmaps can aggregate positions in pitch coordinates.

| Platform | Role |
| --- | --- |
| Laptop | Development and GPU-accelerated testing in Docker |
| Raspberry Pi 5 (4 GB, ARM64) | Portable edge deployment |
| Android tablet | SSH administration and planned dashboard viewing |

## Implementation documentation

M1 established a GPU-accelerated Ubuntu 24.04 Docker environment on Windows 11 with WSL 2. Validation covered CUDA-enabled PyTorch, Python dependency consistency, and YOLO11n person detection on the laptop GPU.

| Platform | Topic | Status |
| --- | --- | --- |
| Laptop | [Development guides](docs/laptop/README.md) · [M1 GPU-accelerated Docker environment](docs/laptop/01_docker_environment.md) | Completed |
| Raspberry Pi | [Networking implementation](https://github.com/Albauddin/raspberry_pi_networking) | Completed and functionally validated |
| Raspberry Pi | Docker runtime environment (ARM64) | In progress |
| Raspberry Pi 5 | [M2 Camera Acquisition supplement — iPhone RTSP feasibility test](docs/acquisition/iphone_rtsp.md) | Validated |
| Raspberry Pi | System optimization | Planned |
| Raspberry Pi | Inference optimization | Planned |
| Raspberry Pi | Power management | Planned |

## Results and limitations

Preliminary Raspberry Pi networking tests validated offline hotspot and SSH access, upstream Wi-Fi reconnection, and recovery of hotspot components. The [standalone networking project](https://github.com/Albauddin/raspberry_pi_networking) documents throughput, latency, and the single-radio limitation. The Raspberry Pi 5 decoded the iPhone stream at 60 FPS in real time. End-to-end application accuracy, frame rate, and latency remain to be evaluated.

## Development roadmap

**M4 Field Detection and Calibration is next.** Later work includes tracking, projection, and the dashboard. End-to-end measurements on the Raspberry Pi will guide inference, system, and power optimization.
