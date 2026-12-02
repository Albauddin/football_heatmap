
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# Configuration
# ============================================================

DEFAULT_IMAGE = "outputs/field_inspection/outdoor_original.png"
DEFAULT_OUTPUT = "outputs/field_calibration"

DEFAULT_TOLERANCE = (5, 10, 15)
DEFAULT_KERNEL_SIZE = 31

SAMPLE_SIZE = 7
DEFAULT_BRUSH_SPACING = 20


# ============================================================
# Reusable image-processing functions
# ============================================================

def sample_colour(hsv, x, y, size=SAMPLE_SIZE):
    """Sample the median HSV colour around an image coordinate."""

    height, width = hsv.shape[:2]

    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Sample position outside image")

    radius = size // 2

    region = hsv[
        max(0, y - radius):min(height, y + radius + 1),
        max(0, x - radius):min(width, x + radius + 1),
    ]

    return np.median(
        region.reshape(-1, 3),
        axis=0,
    ).astype(np.int32)


def calculate_thresholds(samples, tolerance):
    """Calculate adaptive HSV thresholds from selected samples."""

    sample_array = np.array(samples, dtype=np.int32)
    tolerance = np.array(tolerance, dtype=np.int32)

    lower = np.clip(
        np.min(sample_array, axis=0) - tolerance,
        [0, 0, 0],
        [179, 255, 255],
    ).astype(np.uint8)

    upper = np.clip(
        np.max(sample_array, axis=0) + tolerance,
        [0, 0, 0],
        [179, 255, 255],
    ).astype(np.uint8)

    return lower, upper



def keep_seeded_components(mask, seed_points, radius=3):
    """Retain foreground components associated with selected points."""

    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
    )

    if num_labels <= 1:
        return np.zeros_like(mask)

    height, width = mask.shape[:2]

    keep_labels = set()

    for x, y in seed_points:

        if not (0 <= x < width and 0 <= y < height):
            continue

        # Inspect a neighbourhood around the selected point
        region = labels[
            max(0, y - radius):min(height, y + radius + 1),
            max(0, x - radius):min(width, x + radius + 1),
        ]

        # Exclude background pixels (label 0)
        foreground = region[region > 0]

        if foreground.size == 0:
            continue

        # Find the most frequent foreground label
        counts = np.bincount(foreground)

        selected_label = int(np.argmax(counts))

        keep_labels.add(selected_label)

    # Retain all components associated with selected points
    result = np.zeros_like(mask)

    if keep_labels:
        result[np.isin(labels, list(keep_labels))] = 255

    return result


def apply_closing(mask, kernel_size=DEFAULT_KERNEL_SIZE):
    """Refine the mask using morphological closing."""

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number")

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_size, kernel_size),
    )

    return cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
    )


def create_overlay(frame, mask, alpha=0.35):
    """Visualize selected regions over the original frame."""

    overlay = frame.copy()

    overlay[mask > 0] = (0, 255, 0)

    return cv2.addWeighted(
        frame,
        1 - alpha,
        overlay,
        alpha,
        0,
    )



def segment_field(
    hsv,
    lower,
    upper,
    seed_points,
    use_cca=True,
    use_closing=True,
    kernel_size=DEFAULT_KERNEL_SIZE,
):
    """Execute the field segmentation pipeline."""

    # Stage 1: Adaptive HSV segmentation
    raw_mask = cv2.inRange(hsv, lower, upper)

    # Stage 2: Reconnect nearby surface regions
    if use_closing:
        closed_mask = apply_closing(
            raw_mask,
            kernel_size,
        )
    else:
        closed_mask = raw_mask.copy()

    # Stage 3: Retain user-selected connected regions
    cca_mask = keep_seeded_components(
        closed_mask,
        seed_points,
    )

    # Select final result
    if use_cca:
        final_mask = cca_mask.copy()
    else:
        final_mask = closed_mask.copy()

    return raw_mask, cca_mask, final_mask


# ============================================================
# Interactive OpenCV interface
# ============================================================

class FieldCalibration:

    def __init__(self, image_path, output_dir):

        self.image_path = Path(image_path)
        self.output_dir = Path(output_dir)

        self.frame = cv2.imread(str(self.image_path))

        if self.frame is None:
            raise RuntimeError(
                f"Cannot load image: {self.image_path}"
            )

        self.hsv = cv2.cvtColor(
            self.frame,
            cv2.COLOR_BGR2HSV,
        )

        self.height, self.width = self.frame.shape[:2]

        self.samples = []
        self.points = []

        # Brush interaction state
        self.strokes = []
        self.drawing = False
        self.stroke_start = None

        self.last_cursor_point = None
        self.distance_to_next_sample = 0.0

        self.preview_dirty = True

        self.lower = None
        self.upper = None

        self.raw_mask = np.zeros(
            (self.height, self.width),
            dtype=np.uint8,
        )

        self.cca_mask = self.raw_mask.copy()
        self.final_mask = self.raw_mask.copy()
        self.overlay = self.frame.copy()

        self.window = "Field Calibration"
        self.preview_window = "Segmentation Preview"

        self.preview_width = min(960, self.width)

        self.preview_height = round(
            self.height * self.preview_width / self.width
        )

        self.dirty = True
        self.latency_ms = 0.0



    def add_sample(self, x, y):
        """Collect one HSV sample and its seed coordinates."""

        x = int(round(x))
        y = int(round(y))

        if not (0 <= x < self.width and 0 <= y < self.height):
            return

        sample = sample_colour(self.hsv, x, y)

        self.samples.append(sample)
        self.points.append((x, y))

        self.preview_dirty = True


    def extend_stroke(self, point):
        """Collect regularly spaced samples along a stroke."""

        spacing = max(
            1,
            cv2.getTrackbarPos(
                "Brush spacing",
                self.preview_window,
            ),
        )

        start = np.array(
            self.last_cursor_point,
            dtype=np.float64,
        )

        end = np.array(
            point,
            dtype=np.float64,
        )

        delta = end - start
        length = np.linalg.norm(delta)

        if length == 0:
            return

        direction = delta / length

        distance = self.distance_to_next_sample

        while distance <= length:

            sample_point = start + direction * distance

            self.add_sample(
                sample_point[0],
                sample_point[1],
            )

            distance += spacing

        self.distance_to_next_sample = distance - length
        self.last_cursor_point = point


    def finish_stroke(self):
        """Finalize the stroke and request segmentation."""

        if not self.drawing:
            return

        self.drawing = False

        start = self.stroke_start
        end = len(self.samples)

        if start is not None and end > start:

            self.strokes.append((start, end))

            print(
                f"Stroke {len(self.strokes)} completed | "
                f"New samples: {end - start} | "
                f"Total samples: {end}",
                flush=True,
            )

            self.dirty = True

        self.stroke_start = None
        self.last_cursor_point = None
        self.distance_to_next_sample = 0.0
        self.preview_dirty = True


    def on_mouse(self, event, x, y, flags, param):

        # Finish even if the mouse is released outside the image
        if event == cv2.EVENT_LBUTTONUP:
            self.finish_stroke()
            return

        if (
            event == cv2.EVENT_MOUSEMOVE
            and self.drawing
            and not (flags & cv2.EVENT_FLAG_LBUTTON)
        ):
            self.finish_stroke()
            return

        if not (
            0 <= x < self.preview_width
            and 0 <= y < self.preview_height
        ):
            return

        # Convert preview coordinates to original coordinates
        image_x = min(
            self.width - 1,
            int(x * self.width / self.preview_width),
        )

        image_y = min(
            self.height - 1,
            int(y * self.height / self.preview_height),
        )

        point = (image_x, image_y)

        if event == cv2.EVENT_LBUTTONDOWN:

            self.finish_stroke()

            self.drawing = True
            self.stroke_start = len(self.samples)

            self.add_sample(*point)

            self.last_cursor_point = point

            self.distance_to_next_sample = max(
                1,
                cv2.getTrackbarPos(
                    "Brush spacing",
                    self.preview_window,
                ),
            )

        elif (
            event == cv2.EVENT_MOUSEMOVE
            and self.drawing
            and flags & cv2.EVENT_FLAG_LBUTTON
        ):
            self.extend_stroke(point)



    def on_change(self, value):

        self.dirty = True


    def create_windows(self):

        cv2.namedWindow(
            self.window,
            cv2.WINDOW_AUTOSIZE,
        )

        cv2.namedWindow(
            self.preview_window,
            cv2.WINDOW_AUTOSIZE,
        )

        cv2.setMouseCallback(
            self.window,
            self.on_mouse,
        )

        cv2.createTrackbar(
            "H tolerance",
            self.preview_window,
            DEFAULT_TOLERANCE[0],
            90,
            self.on_change,
        )

        cv2.createTrackbar(
            "S tolerance",
            self.preview_window,
            DEFAULT_TOLERANCE[1],
            255,
            self.on_change,
        )

        cv2.createTrackbar(
            "V tolerance",
            self.preview_window,
            DEFAULT_TOLERANCE[2],
            255,
            self.on_change,
        )

        cv2.createTrackbar(
            "CCA",
            self.preview_window,
            1,
            1,
            self.on_change,
        )

        cv2.createTrackbar(
            "Closing",
            self.preview_window,
            1,
            1,
            self.on_change,
        )

        cv2.createTrackbar(
            "Kernel radius",
            self.preview_window,
            DEFAULT_KERNEL_SIZE // 2,
            50,
            self.on_change,
        )


    def get_settings(self):

        tolerance = [
            cv2.getTrackbarPos(
                "H tolerance", self.preview_window
            ),
            cv2.getTrackbarPos(
                "S tolerance", self.preview_window
            ),
            cv2.getTrackbarPos(
                "V tolerance", self.preview_window
            ),
        ]

        use_cca = bool(
            cv2.getTrackbarPos(
                "CCA", self.preview_window
            )
        )

        use_closing = bool(
            cv2.getTrackbarPos(
                "Closing", self.preview_window
            )
        )

        kernel_radius = cv2.getTrackbarPos(
            "Kernel radius",
            self.preview_window,
        )

        kernel_size = 2 * kernel_radius + 1

        return {
            "tolerance": tolerance,
            "use_cca": use_cca,
            "use_closing": use_closing,
            "kernel_size": kernel_size,
        }


    def update_segmentation(self):

        if not self.samples:

            self.lower = None
            self.upper = None

            self.raw_mask.fill(0)
            self.cca_mask.fill(0)
            self.final_mask.fill(0)

            self.overlay = self.frame.copy()
            self.latency_ms = 0.0

            return

        settings = self.get_settings()

        start = time.perf_counter()

        self.lower, self.upper = calculate_thresholds(
            self.samples,
            settings["tolerance"],
        )

        (
            self.raw_mask,
            self.cca_mask,
            self.final_mask,
        ) = segment_field(
            self.hsv,
            self.lower,
            self.upper,
            seed_points=self.points,
            use_cca=settings["use_cca"],
            use_closing=settings["use_closing"],
            kernel_size=settings["kernel_size"],
        )

        self.latency_ms = (
            time.perf_counter() - start
        ) * 1000

        self.overlay = create_overlay(
            self.frame,
            self.final_mask,
        )

        coverage = (
            np.count_nonzero(self.final_mask)
            / self.final_mask.size
            * 100
        )

        print(
            f"Samples: {len(self.samples)} | "
            f"Lower: {self.lower.tolist()} | "
            f"Upper: {self.upper.tolist()} | "
            f"CCA: {settings['use_cca']} | "
            f"Closing: {settings['use_closing']} | "
            f"Kernel: {settings['kernel_size']} | "
            f"Coverage: {coverage:.2f}% | "
            f"Latency: {self.latency_ms:.2f} ms",
            flush=True,
        )


    def render(self):

        display = self.frame.copy()

        for index, point in enumerate(self.points, start=1):

            cv2.circle(
                display,
                point,
                7,
                (0, 0, 255),
                -1,
            )

        display = cv2.resize(
            display,
            (self.preview_width, self.preview_height),
        )

        cv2.imshow(self.window, display)

        # Display mask and overlay side by side
        mask_bgr = cv2.cvtColor(
            self.final_mask,
            cv2.COLOR_GRAY2BGR,
        )

        panel_width = self.preview_width // 2

        panel_height = round(
            self.height * panel_width / self.width
        )

        mask_preview = cv2.resize(
            mask_bgr,
            (panel_width, panel_height),
            interpolation=cv2.INTER_NEAREST,
        )

        overlay_preview = cv2.resize(
            self.overlay,
            (panel_width, panel_height),
            interpolation=cv2.INTER_AREA,
        )

        cv2.putText(
            mask_preview,
            "Final mask",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )

        cv2.putText(
            overlay_preview,
            "Field overlay",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )

        preview = np.hstack([
            mask_preview,
            overlay_preview,
        ])

        cv2.imshow(
            self.preview_window,
            preview,
        )


    def undo_sample(self):
        """Remove the entire most recent stroke."""

        self.finish_stroke()

        if not self.strokes:
            return

        start, end = self.strokes.pop()

        del self.samples[start:end]
        del self.points[start:end]

        self.dirty = True
        self.preview_dirty = True

        print(
            f"Last stroke removed | "
            f"Removed samples: {end - start} | "
            f"Remaining samples: {len(self.samples)}",
            flush=True,
        )


    def reset_samples(self):

        self.samples.clear()
        self.points.clear()

        self.dirty = True

        print("All samples reset")


    def save_calibration(self):

        if not self.samples:
            print("Select surface colours first")
            return

        # Ensure saved results reflect current settings
        if self.dirty:
            self.update_segmentation()
            self.render()
            self.dirty = False

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        images = {
            "original.png": self.frame,
            "hsv_mask.png": self.raw_mask,
            "cca_mask.png": self.cca_mask,
            "final_mask.png": self.final_mask,
            "overlay.png": self.overlay,
        }

        for filename, image in images.items():

            path = self.output_dir / filename

            if not cv2.imwrite(str(path), image):
                raise RuntimeError(
                    f"Cannot save image: {path}"
                )

        config = {
            "schema_version": 2,
            "reference_image": str(self.image_path),
            "image_width": self.width,
            "image_height": self.height,
            "colour_space": "HSV",
            "sample_size": SAMPLE_SIZE,
            "threshold_method": "sample_range",
            "samples": [
                {
                    "position": list(point),
                    "hsv": sample.tolist(),
                }
                for point, sample in zip(
                    self.points,
                    self.samples,
                )
            ],
            "lower_hsv": self.lower.tolist(),
            "upper_hsv": self.upper.tolist(),
            "settings": self.get_settings(),
            "connectivity": 8,
            "component_selection": "sample_seeded",
            "seed_radius": 3,
            "processing_order": [
                "adaptive_hsv",
                "closing",
                "seeded_cca",
            ],
            "morphology": "closing",
            "kernel_shape": "rectangular",
            "mask_coverage_percent": (
                np.count_nonzero(self.final_mask)
                / self.final_mask.size
                * 100
            ),
            "segmentation_latency_ms": self.latency_ms,
        }

        config_path = (
            self.output_dir / "calibration.json"
        )

        with config_path.open("w", encoding="utf-8") as file:

            json.dump(
                config,
                file,
                indent=4,
            )

        print("\nCalibration saved")
        print(f"Output directory: {self.output_dir}")
        print(f"Configuration: {config_path}")


    def run(self):

        print("\nField Calibration")
        print("-------------------------")
        print("Left click: Add colour sample")
        print("U: Undo last sample")
        print("R: Reset all samples")
        print("S: Save calibration")
        print("Q: Quit")
        print("-------------------------\n")

        try:

            self.create_windows()

            while True:

                if self.dirty:

                    self.update_segmentation()
                    self.render()

                    self.dirty = False

                key = cv2.waitKey(20) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("u"):
                    self.undo_sample()

                elif key == ord("r"):
                    self.reset_samples()

                elif key == ord("s"):
                    self.save_calibration()

        finally:

            cv2.destroyAllWindows()


# ============================================================
# Command-line interface
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Interactive football field calibration"
    )

    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help="Path to the reference image",
    )

    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Directory for calibration results",
    )

    return parser.parse_args()


def main():

    args = parse_args()

    calibration = FieldCalibration(
        image_path=args.image,
        output_dir=args.output,
    )

    calibration.run()


if __name__ == "__main__":
    main()
