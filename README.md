# Football Heatmap

Football Heatmap is a work-in-progress computer vision project that aims to show where players spend time on a football pitch using live or recorded camera footage. The goal is to run the system on a portable Raspberry Pi and view the results from a tablet on the local network.

## System architecture and methodology

The implemented pipeline acquires frames, optionally schedules them for real-time processing, runs YOLO person detection, and can filter and display or record the detections. Offline calibration from a stationary-camera reference image combines surface selection with editable pitch boundaries. At startup, `--calibration` loads the confirmed playing-area mask so the pipeline can reject detections whose estimated ground contact falls outside the field.

![Confirmed playing area shown in green on the reference frame](docs/assets/m4_confirmed_field_overlay.png)

The green region shows the confirmed quadrilateral clipped to the camera frame.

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
| Laptop | [M2 and M3 Video acquisition and YOLO person detection](docs/laptop/02_03_acquisition_detection.md) | Completed |
| Laptop | [M4 Field detection and calibration](docs/laptop/04_field_detection_calibration.md) | Completed |
| Raspberry Pi | [Networking implementation](https://github.com/Albauddin/raspberry_pi_networking) | Completed and functionally validated |
| Raspberry Pi | Docker runtime environment (ARM64) | In progress |
| Raspberry Pi 5 | [M2 Camera Acquisition supplement — iPhone RTSP feasibility test](docs/acquisition/iphone_rtsp.md) | Validated |
| Raspberry Pi | System optimization | Planned |
| Raspberry Pi | Inference optimization | Planned |
| Raspberry Pi | Power management | Planned |

## Results and limitations

Preliminary Raspberry Pi networking tests validated offline hotspot and SSH access, upstream Wi-Fi reconnection, and recovery of hotspot components. The Raspberry Pi 5 decoded the iPhone stream at 60 FPS in real time. End-to-end accuracy, frame rate, and latency on the Pi remain to be evaluated. [Standalone networking results](https://github.com/Albauddin/raspberry_pi_networking)

## Development roadmap

**M5 Multi-object tracking is next.** Later milestones will project tracks onto the pitch, aggregate positions into heatmaps, and serve the results through a local dashboard. End-to-end measurements on the Raspberry Pi will guide inference, system, and power optimization.
