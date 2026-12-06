
import argparse
import time
import cv2
import numpy as np

from pathlib import Path
from src.acquisition import FrameSource
from src.detection import PersonDetector
from src.scheduler import FrameScheduler
from src.profiler import PipelineProfiler
from src.field_filter import FieldFilter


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

    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Path to a confirmed field calibration JSON",
    )

    parser.add_argument(
        "--render-mode",
        choices=["boxes", "points"],
        default="boxes",
        help="Detection visualization style",
    )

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

        field_filter = None

        if args.calibration is not None:

            field_filter = FieldFilter(
                args.calibration
            )

            if (
                width != field_filter.width
                or height != field_filter.height
            ):

                raise ValueError(
                    f"Source resolution {width}x{height} "
                    f"does not match calibration "
                    f"{field_filter.width}x"
                    f"{field_filter.height}"
                )
            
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

        total_detections = 0
        accepted_detections = 0
        rejected_detections = 0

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

            detection_count = (
                len(result.boxes)
                if result.boxes is not None
                else 0
            )

            total_detections += detection_count

            if field_filter is not None:

                with profiler.measure("field_filtering"):

                    field_filter.validate_frame(frame)

                    if detection_count > 0:

                        boxes = (
                            result.boxes.xyxy
                            .cpu()
                            .numpy()
                        )

                        accepted = field_filter.filter_boxes(
                            boxes
                        )

                        indices = np.flatnonzero(
                            accepted
                        ).tolist()

                        result = result[indices]

                        kept_count = len(indices)

                    else:

                        kept_count = 0

            else:

                kept_count = detection_count

            accepted_detections += kept_count

            rejected_detections += (
                detection_count - kept_count
            )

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

        print("\n=== Detection statistics ===")

        print(
            f"Field filtering: "
            f"{'Enabled' if field_filter else 'Disabled'}"
        )

        print(f"Total detections: {total_detections}")
        print(f"Accepted detections: {accepted_detections}")
        print(f"Rejected detections: {rejected_detections}")

        if frame_count > 0:

            print(
                f"Average raw detections/frame: "
                f"{total_detections / frame_count:.2f}"
            )

            print(
                f"Average accepted detections/frame: "
                f"{accepted_detections / frame_count:.2f}"
            )

        if total_detections > 0:

            rejection_ratio = (
                rejected_detections
                / total_detections * 100
            )

            print(
                f"Rejection ratio: "
                f"{rejection_ratio:.2f}%"
            )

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
