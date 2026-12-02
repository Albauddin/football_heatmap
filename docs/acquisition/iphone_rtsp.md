# M2 Camera Acquisition supplement — iPhone RTSP

An iPhone running OctoStream for iOS was validated as a wireless IP camera for the Raspberry Pi 5.

## Configuration

| Setting | Value |
| --- | --- |
| Application | OctoStream for iOS |
| Network | Raspberry Pi hotspot `IB_wifi` |
| Protocol | RTSP over TCP |
| URL | `rtsp://10.42.0.96:554/stream` |
| Codec | H.264 Baseline |
| Resolution | 1080 × 1920 |
| Frame rate | 60 FPS |

## Commands

Install FFmpeg if required.

```bash
sudo apt install ffmpeg -y
```

Validate the stream.

```bash
ffprobe -rtsp_transport tcp rtsp://10.42.0.96:554/stream
```

Extract one image.

```bash
ffmpeg -rtsp_transport tcp \
    -i rtsp://10.42.0.96:554/stream \
    -frames:v 1 -y camera_test.jpg
```

Benchmark continuous video decoding for 30 seconds with audio disabled and output discarded.

```bash
ffmpeg -hide_banner -benchmark \
    -rtsp_transport tcp \
    -i rtsp://10.42.0.96:554/stream \
    -t 30 -an -f null -
```

## Validated benchmark results

| Metric | Result |
| --- | --- |
| Resolution | 1080 × 1920 |
| Source FPS | 60 |
| Decoded frames | 1801 |
| Processing speed | 1.01x |
| Elapsed time | 29.650 s |
| User CPU time | 9.315 s |
| System CPU time | 0.119 s |
| Equivalent single-core CPU utilization | 31.82% |
| Peak process memory | 133.3 MiB |
| Reported decoding errors | 0 |

## Conclusion

The Raspberry Pi 5 sustained real-time decoding of the wireless H.264 stream at portrait Full HD and 60 FPS. Retain the current resolution and frame rate until a measured performance bottleneck warrants a change.

OpenCV integration, YOLO inference on the live stream, end-to-end latency measurement, and iPhone Personal Hotspot compatibility remain pending. Development resumes at M4 (Field Detection and Calibration).
