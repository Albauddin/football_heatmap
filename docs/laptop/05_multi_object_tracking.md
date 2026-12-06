# M5 Multi-object tracking

**Status** · Completed for recorded video on the development laptop

YOLO detects people. ByteTrack links detections across frames and assigns persistent track IDs. The pipeline can keep only observations inside the calibrated pitch and export their IDs, boxes, confidence, ground points and source timing for M6 homography and M7 heatmaps.

## Runtime pipeline

```mermaid
flowchart TD
    A["Video or camera"] --> B["Frame acquisition"]
    B --> C["Optional real-time scheduling"]
    C --> D{"Tracking enabled?"}
    D -->|Yes| E["YOLO + ByteTrack"]
    D -->|No| F["YOLO detection"]
    E --> G["Optional field filtering"]
    F --> G
    G --> H["Extract observations in tracking mode"]
    H --> I["In-memory statistics"]
    H --> J["Optional JSONL export"]
    G --> K["Render if displaying or recording"]
    K --> L["Optional display"]
    K --> M["Optional offline recording"]
    J -.-> N["Future M6 projection and M7 heatmaps"]
```

Each processed frame runs one YOLO inference through `model.track(persist=True)` or `model.predict()`. Tracking before filtering lets ByteTrack maintain IDs through temporary boundary crossings. People outside the pitch can still be tracked internally. The confirmed binary mask removes them from accepted observations and rendered output using the box bottom centre `((x1 + x2) / 2, y2)`. [M4 calibration](04_field_detection_calibration.md)

| Responsibility | Implementation |
|---|---|
| Acquisition and scheduling | [acquisition.py](../../src/acquisition.py) `FrameSource.read()`, [scheduler.py](../../src/scheduler.py) `FrameScheduler.should_process()` |
| YOLO and tracker integration | [detection.py](../../src/detection.py) `PersonDetector.detect()` and `track()` |
| Field mask and ground point | [field_filter.py](../../src/field_filter.py) `FieldFilter.filter_boxes()` and `ground_contact_point()` |
| Observation types and extraction | [tracking.py](../../src/tracking.py) `TrackingFrame`, `TrackedPlayer`, `extract_tracking_frame()` |
| Point rendering | [visualization.py](../../src/visualization.py) `draw_detection_points()` |
| Pipeline, statistics and export | [main.py](../../src/main.py) `main()`, with stage timing in [profiler.py](../../src/profiler.py) `PipelineProfiler` |

## ByteTrack association

Ultralytics supplies ByteTrack. It integrates with YOLO, avoids an extra appearance model and uses weak detections to recover active tracks during partial occlusion. Its measured overhead was small on the laptop. The stationary camera reduces the need for camera-motion compensation, making this a reasonable candidate for later Pi testing.

```mermaid
flowchart TD
    A["YOLO person detections"] --> B["Split by confidence"]
    B -->|High| C["Stage 1 association"]
    D["Confirmed active and lost tracks"] --> E["Kalman prediction"] --> C
    C -->|Unmatched active tracks| F["Stage 2 association"]
    B -->|Low| F
    C -->|Remaining high detections| G["Confirm tentative tracks, then initialize new ones"]
    C -->|Matches| H["Update active tracks or recover lost IDs"]
    F -->|Matches| H
    F -->|Unmatched| I["Mark active tracks lost"]
    I --> J["Remove stale lost tracks after buffer expires"]
    G --> K["Emit current confirmed tracks with IDs"]
    H --> K
```

The Kalman filter predicts box centre, aspect ratio and height from the track's estimated motion and uncertainty. A matched detection corrects the prediction. IoU is intersection area divided by union area. ByteTrack uses IoU-based costs and `lap.lapjv()` to find compatible one-to-one assignments. The second pass uses IoU alone with a cost limit of 0.50. Remaining high-confidence detections can confirm tentative tracks or seed new IDs. Low-confidence detections only support the second pass.

| [Configuration](../../configs/bytetrack.yaml) | Value | Purpose |
|---|---:|---|
| `tracker_type` | `bytetrack` | Select Ultralytics ByteTrack |
| `track_high_thresh` | 0.25 | Minimum confidence for the first pass |
| `track_low_thresh` | 0.10 | Exclusive lower bound for the second pass |
| `new_track_thresh` | 0.25 | Minimum confidence to start a new track |
| `track_buffer` | 120 | Maximum lost age in tracker updates before expiry |
| `match_thresh` | 0.80 | First-pass association cost limit |
| `fuse_score` | `True` | Include detection confidence in first-pass and tentative-track costs |

Tracking uses a YOLO cutoff of 0.10 to preserve detections for the second pass. Detection-only mode defaults to 0.25. With score fusion, the 0.80 limit applies to the combined cost. In Ultralytics 8.4.223, a lost track expires when its update age exceeds the buffer. Wall-clock retention depends on the update rate, and recovering an ID still requires a match. Increasing the buffer from 30 to 120 reduced observed IDs only from 52 to 50 over the same unfiltered 600 frames.

## Observations and visualization

Coordinates stay in the original camera image. This format gives later projection and heatmap code a stable input independent of Ultralytics result objects.

```mermaid
classDiagram
    TrackingFrame "1" *-- "0..*" TrackedPlayer : players
```

```json
{
  "frame_index": 125,
  "timestamp_s": 4.166667,
  "players": [
    {"track_id": 7, "bbox_xyxy": [410, 320, 458, 472], "ground_point": [434.0, 472.0], "confidence": 0.93}
  ]
}
```

With `--save-tracks`, JSON Lines writes one independently readable record per processed frame, including empty `players` arrays. Skipped frames produce no records. Each run overwrites the selected path. The export supports offline testing without rerunning inference. Runtime statistics keep counts and first/last timestamps per ID plus total observations and empty frames, using memory proportional to unique IDs. At 30 FPS, ID 6 spanned 10.67 s from first to last sighting and had 215 observations, about 7.17 s of sampled observations.

![Ground-contact markers and track IDs on a football pitch](../assets/m5_tracking_points.png)

*Ground-contact markers and ByteTrack IDs rendered by `draw_detection_points()` in `src/visualization.py` after confirmed field filtering. Point mode omits confidence labels and shows markers alone in detection-only mode. Box mode renders bounding boxes.*

## Scheduler and validation

The scheduler passes selected frames to ByteTrack and preserves the original frame index. For fixed-rate video, `timestamp_s = frame_index / source_fps`. Skips make observations unevenly spaced. ByteTrack still advances one prediction step per update. Scheduler timings include intentional waiting. Live camera timestamps remain future work.

```text
Source frames     100  101  102  103  104  105
Tracker inputs   100   ·   102  103   ·   105
Export indices   100   ·   102  103   ·   105
```

### Sequential benchmark

Lenovo LOQ-15IRX9, RTX 4060 Laptop GPU (8 GB), WSL 2 and GPU-enabled Docker. Ultralytics 8.4.223 and YOLO11n processed 600 consecutive outdoor frames at 1920 × 1080 and 30 source FPS. All runs used inference size 1920, confidence 0.10, confirmed field filtering and excluded model warm-up.

| Metric | Detection | Tracking | + JSONL | + JSONL and GUI |
|---|---:|---:|---:|---:|
| Pipeline FPS | 61.48 | 56.54 | 54.56 | 27.23 |
| Frame time (ms) | 16.27 | 17.68 | 18.33 | 36.72 |
| Detection stage with tracking where enabled (ms) | 14.10 | 15.32 | 15.78 | 21.36 |
| Field filtering (ms) | 0.30 | 0.25 | 0.26 | 0.35 |
| Extraction / JSONL (ms) | — | 0.29 / — | 0.31 / 0.11 | 0.37 / 0.16 |
| Rendering / display / GUI handling (ms) | — | — | — | 1.69 / 0.76 / 9.71 |

Tracking plus extraction reduced throughput by 8.04%. The detection-stage difference of 1.22 ms estimates the added tracking cost from separate runs. Inference and GUI handling dominated, and both varied between these single-run comparisons.

All three tracking runs returned 7,868 observations before field filtering, rejected 1,631 and retained 6,237 (10.39 per frame) across 32 IDs with zero empty frames. The sequential JSONL validation reported 600 records over 20 s (1,160.30 KiB), valid JSON, increasing indices and timestamps, unique IDs per frame and matching runtime totals.

### Real-time benchmark

Tracking, confirmed field filtering, point display and JSONL export achieved **29.27 FPS at a 30 FPS target**. Of 612 source frames, 600 were processed in 20.50 s and 12 skipped (1.96%). The run recorded 34 IDs and 6,234 observations (10.39 per frame) with zero empty frames. Timestamp checks passed. The 599 intervals comprised 590 one-frame gaps (33.33 ms), eight two-frame gaps (66.67 ms) and one five-frame gap (166.67 ms).

## Run it

Run from the repository root in the [laptop Docker environment](01_docker_environment.md) with the default video and weights. Supply a confirmed calibration for field filtering.

| Flag | Default | Purpose |
|---|---|---|
| `--track` | Off | Enable persistent tracking |
| `--tracker` | `configs/bytetrack.yaml` | Tracker YAML |
| `--track-conf` | 0.10 | Tracking-mode YOLO cutoff |
| `--save-tracks` | Off | Write JSONL (requires `--track`) |
| `--tracks-output` | `outputs/tracking_data.jsonl` | Export path |
| `--render-mode` | `boxes` | Use `boxes` or `points` when rendering |

```bash
calibration=outputs/field_calibration_temp/calibration.json

python -m src.main --max-frames 600 --profile
python -m src.main --track --calibration "$calibration" --max-frames 600 --profile
python -m src.main --track --calibration "$calibration" --max-frames 600 --save-tracks --profile
python -m src.main --track --calibration "$calibration" --realtime --fps 30 --render-mode points --show --profile
```

Display and offline recording are independently enabled with `--show` and `--save-video`. Real-time mode supports display and JSONL export. See [M2–M3 for the other CLI flags](02_03_acquisition_detection.md). The Docker install now pins `lap==0.5.14` for linear assignment.

## Limitations and next milestone

Track IDs represent algorithmic tracks. Occlusion fragmented IDs, including for one goalkeeper. The 20-second clip had 12 players and yielded 32 in-field IDs. This is accepted for the MVP. Ground points are approximate, and the mask accepts any person estimated to be inside the pitch. Appearance ReID and variable-time-step motion prediction remain outside the current pipeline. Validation primarily covers one outdoor camera view. Formal MOTA, HOTA and IDF1 need annotated ground truth. Raspberry Pi tracking performance remains untested.

**Next is M6 homography.** For M7, a proposed 10 s minimum of accumulated observations would suppress short tracks. A simulation using 300 observations at 30 FPS qualified 8 of 32 IDs and retained 4,251 of 6,237 observations (68.16%). Future accumulation should preserve early observations of qualifying tracks, account for skipped frames and missed detections, and exclude positions held only for display. JSONL remains optional for debugging. Heatmaps, visualizations and aggregate analysis are candidates for permanent outputs.
