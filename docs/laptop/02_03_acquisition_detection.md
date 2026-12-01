# M2 Video acquisition and M3 YOLO person detection

**Status** · Completed for recorded video on the development laptop

The Football Heatmap project develops a portable, real-time football analysis pipeline on a laptop before Raspberry Pi deployment. M2 and M3 provide frames and person detections for M4 field detection and calibration, M5 tracking, M6 homography and spatial projection, M7 heatmap generation, and M8 dashboard and storage.

## Development environment

The validation laptop was a Lenovo LOQ-15IRX9 with an Intel Core i7, 24 GB RAM and an NVIDIA RTX 4060 Laptop GPU with 8 GB VRAM. It ran Windows 11 with WSL 2 (Ubuntu-D) and Docker Desktop. The Ubuntu 24.04 image is `football_heatmap:dev` and runs as `football_heatmap_dev`, with the repository at `/workspace` and the Python environment at `/opt/venv`. The M1 pins carry forward: PyTorch 2.11.0+cu128, Torchvision 0.26.0+cu128, Ultralytics 8.4.223, OpenCV 5.1.0.95 and NumPy 2.5.4. [M1 setup and model weights](01_docker_environment.md)

The Dockerfile adds `libsm6` and `libice6` to satisfy OpenCV's Qt X11 backend inside the image. Compose provides runtime access to WSLg by forwarding `DISPLAY` and mounting the host's WSLg X11 socket directory read-only inside the container. GPU passthrough via `gpus: all` carries forward from M1. [Dockerfile](../../Dockerfile) · [Compose configuration](../../compose.yaml)

```yaml
environment:
  - DISPLAY=${DISPLAY}
volumes:
  - .:/workspace
  - /mnt/wslg/.X11-unix:/tmp/.X11-unix:ro
```

```mermaid
flowchart LR
    subgraph Docker["Docker container"]
        Qt["OpenCV / Qt"]
        DisplayVar["DISPLAY"]
        Mount["/tmp/.X11-unix"]
        YOLO["YOLO11n / PyTorch / CUDA"]
        DisplayVar -->|Selects display| Qt
        Qt --> Mount
    end
    subgraph WSL["WSL 2 / WSLg"]
        Socket["/mnt/wslg/.X11-unix"]
        XWayland["XWayland / Weston"]
        Socket --> XWayland
    end
    subgraph Windows["Windows 11"]
        Screen["Physical display"]
        Driver["NVIDIA driver"]
        GPU["NVIDIA RTX 4060"]
        Driver <--> GPU
    end
    Mount -->|Read-only bind mount| Socket
    XWayland --> Screen
    YOLO <-->|GPU passthrough via WSL 2| Driver
```

From the repository root in WSL, rebuild and open the container shell.

```bash
docker compose up -d --build
docker exec -it football_heatmap_dev bash
```

Inside Docker, check the image libraries, CUDA and the forwarded display. The `ldd` check identified missing Qt backend dependencies during development. After the rebuild, CUDA and OpenCV visualization both worked.

```bash
ldd /opt/venv/lib/python3.12/site-packages/cv2/qt/plugins/platforms/libqxcb.so | grep "not found"
dpkg -l libsm6 libice6
python -c "import torch; print(torch.cuda.is_available())"
echo "$DISPLAY"
ls -lah /tmp/.X11-unix/
```

When OpenCV could not connect to X11, the following checks on the WSL side showed that native applications could not connect either. WSLg logs recorded Weston/XWayland failures. A full Windows restart restored native WSLg access, after which OpenCV worked inside Docker. The compositor failure's root cause remains unconfirmed.

```bash
echo "$DISPLAY"
timeout 10s xclock
timeout 5s xdpyinfo | head -15
```

## Application architecture

```mermaid
flowchart TD
    Input["Recorded video"] --> Read
    subgraph Main["main.py · CLI, orchestration, outputs and statistics"]
        Read["FrameSource"]
        Realtime{"Real-time enabled?"}
        Schedule["FrameScheduler"]
        Detect["PersonDetector"]
        Output{"Any visual output enabled?"}
        Render["Render annotations once"]
        Show["Live display + GUI events"]
        Save["Offline MP4 encoding"]
        Profile["Optional PipelineProfiler"]
        Read --> Realtime
        Realtime -->|Yes| Schedule
        Realtime -->|No| Detect
        Schedule -->|Selected| Detect
        Schedule -->|Skipped| Read
        Detect --> Output
        Output -->|Detection only| Read
        Output -->|Yes| Render
        Render -->|If show| Show
        Render -->|If save-video| Save
        Read -.- Profile
        Schedule -.- Profile
        Detect -.- Profile
        Render -.- Profile
        Show -.- Profile
        Save -.- Profile
    end
```

After enabled outputs complete, the loop reads the next frame. In offline mode, display and recording can run together. Dotted links mark optional timing around pipeline operations.

| Module | Responsibility |
| --- | --- |
| [acquisition.py](../../src/acquisition.py) | Open and validate the source, read frames and metadata, release capture |
| [detection.py](../../src/detection.py) | Load YOLO once and reuse it for person detection |
| [scheduler.py](../../src/scheduler.py) | Select and pace frames against the source timeline |
| [profiler.py](../../src/profiler.py) | Collect optional component wall-clock latency |
| [main.py](../../src/main.py) | Parse arguments, orchestrate processing, handle display, recording and statistics |

## M2 Video acquisition

`FrameSource` wraps `cv2.VideoCapture` and exposes source width, height, FPS and frame count. The validation input, `data/videos/test_video.mp4`, contains 29,731 frames at 1920 × 1080 and about 59.94 FPS (496.01 s). Each decoded frame is BGR `uint8` with shape `(1080, 1920, 3)`.

| Acquisition-only metric | Measured result |
| --- | ---: |
| Frames acquired | 1,000 |
| Elapsed time | 1.087 s |
| Mean acquisition latency | 1.09 ms |
| Recorded-video decoding and acquisition throughput | 919.78 FPS |

Physical camera acquisition remains unvalidated. `FrameSource` accepts integer camera indices, while `--source` passes its value as a string, so `--source 0` does not select camera index 0. The acquisition-only result comes from the handover. The current CLI always initializes the detector.

## M3 YOLO person detection

`PersonDetector` loads `models/yolo11n.pt` once. Each prediction uses GPU index 0 by default, COCO class 0 (person), confidence 0.25 and disabled verbose logging. `--imgsz` controls the YOLO inference size while acquisition remains at 1920 × 1080.

![YOLO person detections on an indoor football court](assets/m2_m3/Screenshot%202026-12-01%20030824.png)

*OpenCV visualization of a recorded frame with YOLO person bounding boxes and confidence scores.*

### Resolution and confidence

| Inference size | Persons in reference frame | Mean persons/frame offline | Preprocess ms | Inference ms | Postprocess ms | Model-stage total ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 5 | 4.99 | 1.13 | 6.58 | 1.33 | 9.04 |
| 960 | 10 | 8.32 | 1.34 | 6.58 | 1.39 | 9.32 |
| 1280 | 11 | 9.65 | 2.46 | 6.58 | 1.36 | 10.40 |
| 1920 | 15 | 11.22 | 2.41 | 9.56 | 1.50 | 13.47 |

The offline experiment used 300 processed frames and 20 warm-up iterations per size, with rendering, display and MP4 encoding disabled. Preprocessing prepares the input tensor, inference runs the model, and postprocessing filters predictions and applies non-maximum suppression. Annotation rendering happens separately. Stage totals retain the reported rounding.

All 15 detections at 1920 on the reference frame were visually confirmed as people, including spectators. At 640 the goalkeeper was detected intermittently in the observed footage. These are counts and qualitative observations from the handover. Accuracy, recall and precision require annotated ground truth. Raising confidence to 0.5 would have removed six detections from the 1920 reference result, so 0.25 remains the provisional default for distant people.

Bars show offline throughput (300 frames, headless and unpaced). The line shows the earlier real-time visualization sweep (600 frames, 30 FPS target, warm-up and optimized GUI handling). Both report processed frames per second.

```mermaid
xychart-beta
    title "Throughput by inference size"
    x-axis "YOLO inference size" [640, 960, 1280, 1920]
    y-axis "Processed FPS" 0 --> 100
    bar [95.25, 92.45, 83.60, 64.51]
    line [22.28, 24.81, 24.91, 22.45]
```

1920 remains the default. It recovered more distant people in the reference comparison, smaller sizes did not consistently improve live throughput, and the final sustained headless run at 1920 met the 30 FPS target to within 0.01 FPS.

## CLI and reproduction

The application uses `argparse`. Run commands inside Docker from `/workspace` with the test video and M1 model weights available.

| Argument | Default | Purpose |
| --- | --- | --- |
| `--source` | `data/videos/test_video.mp4` | Source path |
| `--model` | `models/yolo11n.pt` | YOLO weights path |
| `--imgsz` | `1920` | YOLO inference size |
| `--conf` | `0.25` | Confidence threshold |
| `--max-frames` | `0` | Limit on processed frames, excluding scheduler skips. Zero means unlimited |
| `--show` | Off | Show the live annotated feed |
| `--save-video` | Off | Write an annotated MP4 in offline mode |
| `--output` | `outputs/detection_test.mp4` | Recording destination |
| `--realtime` | Off | Pace and select frames against the source timeline |
| `--fps` | `30.0` | Real-time target in FPS, capped at source FPS |
| `--profile` | Off | Report per-component timing |
| `-h`, `--help` | — | Display available arguments |

GPU index 0 is set by `PersonDetector`. The CLI exposes no device selector. Press Q with the visualization window focused to exit. Offline MP4 recording uses OpenCV `VideoWriter` with MP4V at the original source dimensions and FPS. Rendering runs only for display or recording. Combining `--realtime` and `--save-video` raises an error.

Configuration and output validation commands:

```bash
python -m src.main
python -m src.main --show
python -m src.main --save-video
python -m src.main --show --save-video
python -m src.main --imgsz 1280
python -m src.main --conf 0.35
python -m src.main --show --realtime --fps 30
python -m src.main --help
```

Current CLI equivalents for the initial 600-frame offline benchmark configurations, which were measured before later changes:

```bash
python -m src.main --max-frames 600
python -m src.main --show --max-frames 600
python -m src.main --save-video --max-frames 600
python -m src.main --show --save-video --max-frames 600
```

Final short and sustained benchmark commands:

```bash
python -m src.main --profile --max-frames 600
python -m src.main --realtime --fps 30 --profile --max-frames 600
python -m src.main --show --realtime --fps 30 --profile --max-frames 600
python -m src.main --show --realtime --fps 30 --max-frames 600
python -m src.main --realtime --fps 30 --profile
python -m src.main --show --realtime --fps 30 --profile
```

To repeat the live resolution sweep configuration, append `--imgsz` with a value of 640, 960, 1280 or 1920 to the 600-frame real-time display command without profiling. The offline resolution experiment used separate model-stage measurements. The current profiler reports combined detection time.

## Scheduling and optimization

`FrameScheduler` assumes a constant-frame-rate recording. It computes a timestamp from frame index divided by source FPS, then assigns it to a target interval using `int(timestamp * target_fps)`. It rejects frames in already selected intervals and frames at least one target interval late. It uses `time.perf_counter()` to track elapsed time and `time.sleep()` when the selected frame is early. At 30 FPS the target interval is 33.33 ms.

```mermaid
flowchart TB
    Source["Source ~59.94 FPS: frames 0, 1, 2, 3, 4, 5"]
    Read["VideoCapture.read() decodes each frame"]
    Slots["30 FPS intervals: 0, 0, 1, 1, 2, 2"]
    Selected["Selected on time: 0, 2, 4 → YOLO"]
    Skipped["Already selected interval: 1, 3, 5 → skip"]
    Source --> Read --> Slots
    Slots --> Selected
    Slots --> Skipped
```

The example shows the nominal selection pattern. Late frames can also be dropped to keep pace with playback. Every skipped frame incurs acquisition work, then bypasses detection, rendering and display. Scheduling manages when YOLO runs. Inference latency is measured separately.

The loop dropped the redundant `cv2.waitKey(1)` call on skipped frames, then switched displayed frames to `cv2.pollKey()`. OpenCV still needs event processing to refresh windows and handle keyboard, mouse and window events. Before the timed loop and scheduler clock start, the application runs 20 predictions on a synthetic black `uint8` frame at the original source dimensions to initialize inference resources and reduce cold-start skipping.

```mermaid
xychart-beta
    title "Real-time visualization at 1920, 600 processed frames"
    x-axis ["Initial", "Skip GUI calls", "pollKey", "Warm-up", "Later profiled", "Later unprofiled"]
    y-axis "Processed FPS" 0 --> 32
    bar [13.55, 20.86, 21.95, 22.45, 29.89, 29.47]
```

Throughput rose about 54% after redundant GUI handling was removed. The later rise from 22.45 FPS to roughly 30 FPS occurred in both profiled and unprofiled runs. Its cause remains unconfirmed, and the observations establish no speedup from profiling.

## Performance validation

Pipeline FPS is processed frames divided by elapsed loop time. The earlier unpaced 600-frame runs at 1920 produced 43.87 FPS headless, 34.03 with live display, 31.97 with recording only and 28.47 with display and recording. The final unpaced headless run with warm-up and profiling reached 61.67 FPS over 600 frames.

For the final real-time tests at 1920 with profiling, bars show the 600-frame runs and the line shows the full-video runs. The separate short visualization run without profiling reached 29.47 FPS.

```mermaid
xychart-beta
    title "Short and sustained real-time throughput"
    x-axis ["Headless", "OpenCV visualization"]
    y-axis "Processed FPS" 0 --> 32
    bar [29.95, 29.89]
    line [29.99, 25.78]
```

| Sustained metric | Headless | OpenCV visualization |
| --- | ---: | ---: |
| Source frames | 29,731 | 29,731 |
| Processed frames | 14,878 | 12,791 |
| Skipped frames | 14,853 | 16,940 |
| Elapsed time | 496.04 s | 496.10 s |

Both runs reached end of file without a reported crash and stayed close to the source playback duration of 496.01 s. Headless throughput held at 29.99 FPS. Sustained live throughput was 25.78 FPS against the 30 FPS target.

### Latency profile

`PipelineProfiler` uses context managers and `time.perf_counter()` to measure wall-clock time, with small instrumentation overhead when enabled. It reports call count, mean, minimum, maximum, P95 and accumulated time. P95 is the observed latency within which approximately 95% of calls finished. Detection includes host-side work and device interactions. Acquisition includes skipped frames and the final unsuccessful read. Scheduler time includes intentional waits. Encoding is measured when recording is enabled.

| Mode | Component | Calls | Mean ms | Min ms | Max ms | P95 ms | Total ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Headless | Acquisition | 29,732 | 1.51 | 0.01 | 44.42 | 2.11 | 44,851.20 |
| Headless | Scheduler | 29,731 | 6.19 | 0.00 | 17.46 | 13.75 | 184,016.39 |
| Headless | Detection | 14,878 | 17.89 | 13.17 | 103.78 | 20.04 | 266,122.47 |
| Live | Acquisition | 29,732 | 1.75 | 0.03 | 46.50 | 2.52 | 52,166.91 |
| Live | Scheduler | 29,731 | 0.44 | 0.00 | 10.96 | 5.20 | 12,956.39 |
| Live | Detection | 12,791 | 20.45 | 13.35 | 91.34 | 23.03 | 261,528.65 |
| Live | Rendering | 12,791 | 1.88 | 1.27 | 7.36 | 2.36 | 24,035.16 |
| Live | Display | 12,791 | 0.73 | 0.51 | 4.10 | 0.94 | 9,319.85 |
| Live | GUI handling | 12,791 | 10.51 | 2.46 | 49.65 | 14.06 | 134,391.28 |

From short to sustained visualization, mean acquisition moved from 1.57 to 1.75 ms, detection from 18.13 to 20.45 ms, rendering from 1.78 to 1.88 ms, and display from 0.66 to 0.73 ms. GUI handling had the largest increase, from 4.36 to 10.51 ms (about 141%), and was a significant contributor to the sustained throughput reduction. The cause of the higher GUI latency remains unconfirmed.

To compare with the 33.33 ms budget, divide each component total by processed frames so acquisition and scheduler costs include their extra calls. The measured components account for 33.27 ms per processed frame headless and 38.65 ms with visualization, including scheduler waits.

## GPU validation

Monitor the GPU while inference runs. Capture CSV output from the repository root in a separate shell with `nvidia-smi` available.

```bash
watch -n 1 nvidia-smi
```

```bash
nvidia-smi \
  --query-gpu=timestamp,temperature.gpu,utilization.gpu,memory.used,power.draw,clocks.sm \
  --format=csv -l 1 > outputs/gpu_benchmark.csv
```

The reported RTX 4060 runtime snapshot showed 39% utilization, 339 / 8188 MiB, 47 °C, 22 / 78 W and P0. GPU utilization and the `/python3.12` compute process confirmed accelerated inference alongside the successful CUDA check.

The handover describes an earlier partial trace of about 3 min 49 s. The local `outputs/gpu_benchmark.csv` spans 8 min 47 s and does not identify the application run or mode. Its summary below uses the 494 rows with 339 MiB allocated, positive numeric utilization and power above 0 W and at most 78 W. This excludes idle and startup or shutdown artifacts such as `Unknown Error` values and 590.01 W readings. Active samples span about 8 min 15 s.

| Metric | Verified local CSV |
| --- | ---: |
| Mean GPU utilization | 38.3% |
| Mean / maximum GPU temperature | 51.2 / 53 °C |
| Mean GPU power | 19.8 W |
| Active-workload VRAM | 339 MiB |
| Common later SM clocks | 1335, 1350 and 1470 MHz |

VRAM use was low and consistent during the observed workload, and temperatures settled near 51–53 °C. The samples showed no obvious thermal throttling or GPU saturation. Utilization alone cannot quantify end-to-end capacity, and the reason for the lower observed SM clocks remains unconfirmed.

## Engineering decisions and milestone outcome

| Decision | Reason and consequence |
| --- | --- |
| Keep acquisition, detection, scheduling and profiling modular | Supports independent testing and later integration |
| Keep inference size 1920 and provisional confidence 0.25 | Retains more observed distant-person detections |
| Target 30 FPS with timestamp-based scheduling | Meets the headless processing requirement while maintaining source playback timing |
| Process GUI events only for displayed frames | Removes work on skipped frames |
| Keep the 20-inference warm-up | Reduces cold-start latency and startup skips |
| Make profiling optional | Provides component-level diagnostics on demand |
| Keep OpenCV visualization optional and end GUI tuning for this milestone | The headless path meets the target and the intended deployment uses a browser dashboard |

M2 and M3 validated modular recorded-video acquisition, GPU person detection, configurable outputs, offline MP4 recording, real-time frame selection and optional profiling on the laptop. The headless pipeline sustained 29.99 FPS at 1920 over the full 496-second video, providing the baseline for M4 field detection and calibration. Physical camera capture and Raspberry Pi performance remain unvalidated. Sustained desktop visualization reached 25.78 FPS. Person detections may include spectators, and formal accuracy evaluation remains outstanding.
