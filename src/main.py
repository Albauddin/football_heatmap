
import argparse
import time
import cv2
import numpy as np

from pathlib import Path
from src.acquisition import FrameSource
from src.detection import PersonDetector
from src.scheduler import FrameScheduler
from src.profiler import PipelineProfiler


def parse_args():
    parser = argparse.ArgumentParser(
        description="Football Heatmap Detection Pipeline"
    )

    parser.add_argument(
        "--source",
        default="data/videos/test_video.mp4",
    )

    parser.add_argument(
        "--model",
        default="models/yolo11n.pt",
    )

    parser.add_argument("--imgsz", type=int, default=1920)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-frames", type=int, default=0)

    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save-video", action="store_true")

    parser.add_argument(
        "--output",
        default="outputs/detection_test.mp4",
    )

    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--fps", type=float, default=30.0)

    parser.add_argument("--profile", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    profiler = PipelineProfiler(enabled=args.profile)

    source = FrameSource(args.source)
    writer = None

    try:
        detector = PersonDetector(
            model_path=args.model,
            imgsz=args.imgsz,
            conf=args.conf,
        )

        properties = source.get_properties()

        width = properties["width"]
        height = properties["height"]
        fps = properties["fps"]

        scheduler = None

        if args.realtime:
            if args.save_video:
                raise ValueError(
                    "Recording in real-time mode is not supported yet"
                )

            scheduler = FrameScheduler(
                source_fps=fps,
                target_fps=args.fps,
            )

        if args.show:
            cv2.namedWindow(
                "Football Heatmap",
                cv2.WINDOW_NORMAL,
            )
            cv2.resizeWindow(
                "Football Heatmap", 960, 540
            )

        if args.save_video:
            if fps <= 0:
                raise RuntimeError("Invalid source FPS")

            output_path = Path(args.output)
            output_path.parent.mkdir(
                parents=True, exist_ok=True
            )

            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )

            if not writer.isOpened():
                raise RuntimeError(
                    "Cannot open video writer"
                )

        print("Warming up detection model...")

        warmup_frame = np.zeros(
            (height, width, 3),
            dtype=np.uint8,
        )

        for _ in range(20):
            detector.detect(warmup_frame)

        print("Model warm-up completed")


        frame_count = 0
        source_frame_count = 0
        skipped_frames = 0

        start = time.perf_counter()

        while True:
            if (
                args.max_frames > 0
                and frame_count >= args.max_frames
            ):
                break

            with profiler.measure("acquisition"):
                ret, frame = source.read()

            if not ret:
                break

            frame_index = source_frame_count
            source_frame_count += 1

            if scheduler is not None:

                with profiler.measure("scheduler"):
                    should_process = scheduler.should_process(
                        frame_index
                    )

                if not should_process:
                    skipped_frames += 1
                    continue

            with profiler.measure("detection"):
                result = detector.detect(frame)

            frame_count += 1

            if args.show or args.save_video:

                with profiler.measure("rendering"):
                    annotated_frame = result.plot()

                if writer is not None:
                    with profiler.measure("encoding"):
                        writer.write(annotated_frame)

                if args.show:

                    with profiler.measure("display"):
                        cv2.imshow(
                            "Football Heatmap",
                            annotated_frame,
                        )

                    with profiler.measure("gui_handling"):
                        key = cv2.pollKey()

                    if key & 0xFF == ord("q"):
                        break

            if frame_count % 100 == 0:
                print(
                    f"Processed: {frame_count} | "
                    f"Skipped: {skipped_frames}"
                )

        elapsed = time.perf_counter() - start

        print("\nProcessing completed")
        print(f"Source frames: {source_frame_count}")
        print(f"Frames processed: {frame_count}")
        print(f"Frames skipped: {skipped_frames}")
        print(f"Elapsed time: {elapsed:.2f} s")
        print(f"Pipeline FPS: {frame_count / elapsed:.2f}")

        if args.save_video:
            print(f"Output: {args.output}")

        profiler.report()



    finally:
        source.release()

        if writer is not None:
            writer.release()

        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
