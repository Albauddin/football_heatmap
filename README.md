# Football Heatmap

Football Heatmap is a work-in-progress computer vision project that aims to show where players spend time on a football pitch using live or recorded camera footage. The goal is to run the system on a portable Raspberry Pi and view the results from a tablet on the local network.

## System architecture and methodology

The planned pipeline is camera capture → YOLO person detection → ByteTrack multi-object tracking → homography and pitch projection → heatmap generation → local dashboard. The homography will map tracked positions from the camera view onto the pitch plane so that heatmaps can aggregate positions in pitch coordinates.

| Platform | Role |
| --- | --- |
| Laptop | Development and GPU-accelerated testing in Docker |
| Raspberry Pi 5 (4 GB, ARM64) | Portable edge deployment |
| Android tablet | SSH administration and planned dashboard viewing |

## Development quick start

From the repository root, run `docker compose run --build --rm football_heatmap` to open a development shell. The current Compose configuration requests GPU access. See the [laptop setup guide](docs/laptop/README.md) for host prerequisites and verification.

## Implementation documentation

| Platform | Topic | Status |
| --- | --- | --- |
| Laptop | [Docker development environment, GPU and CUDA configuration, and application dependencies](docs/laptop/README.md) | Docker scaffold available. CUDA and application dependencies are pending. |
| Raspberry Pi | [Networking implementation](https://github.com/Albauddin/raspberry_pi_networking) | Completed and functionally validated |
| Raspberry Pi | Docker runtime environment (ARM64) | In progress |
| Raspberry Pi | System optimization | Planned |
| Raspberry Pi | Camera integration | Planned |
| Raspberry Pi | Inference optimization | Planned |
| Raspberry Pi | Power management | Planned |

## Results and limitations

Preliminary Raspberry Pi networking tests validated offline hotspot and SSH access, upstream Wi-Fi reconnection, and recovery of hotspot components. The [standalone networking project](https://github.com/Albauddin/raspberry_pi_networking) documents throughput, latency, and the single-radio limitation. Application accuracy, frame rate, and streaming performance remain to be evaluated.

## Development roadmap

Bring up the Pi container runtime, integrate the camera, and develop the detection, tracking, projection, and dashboard stages. Use end-to-end measurements on the Pi to guide inference, system, and power optimization.
