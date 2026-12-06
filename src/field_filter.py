import json
import math
from pathlib import Path

import cv2
import numpy as np


class FieldFilter:
    """Filter person detections using confirmed field geometry."""

    def __init__(self, calibration_path):

        self.calibration_path = Path(calibration_path)

        self.config = json.loads(
            self.calibration_path.read_text(
                encoding="utf-8"
            )
        )

        self.validate_configuration()

        self.width = int(
            self.config["image_width"]
        )

        self.height = int(
            self.config["image_height"]
        )

        self.mask_path = (
            self.calibration_path.parent
            / self.config["playing_area"]["mask_file"]
        )

        self.mask = cv2.imread(
            str(self.mask_path),
            cv2.IMREAD_GRAYSCALE,
        )

        self.validate_mask()

        self.coverage_percent = (
            np.count_nonzero(self.mask)
            / self.mask.size * 100
        )

        print("\n=== Field calibration loaded ===")
        print(f"Configuration: {self.calibration_path}")
        print(f"Mask: {self.mask_path}")
        print(f"Resolution: {self.width} x {self.height}")
        print(f"Coverage: {self.coverage_percent:.2f}%")


    def validate_configuration(self):
        """Require confirmed, non-outdated geometry."""

        config = self.config

        if config.get("schema_version") != 7:

            raise ValueError(
                "Unsupported calibration schema"
            )

        geometry = config.get(
            "boundary_geometry", {}
        )

        playing_area = config.get(
            "playing_area", {}
        )

        if not geometry.get("confirmed"):

            raise ValueError(
                "Boundary geometry is not confirmed"
            )

        if geometry.get("outdated"):

            raise ValueError(
                "Boundary geometry is outdated"
            )

        if not playing_area.get("confirmed"):

            raise ValueError(
                "Playing area is not confirmed"
            )

        if (
            playing_area.get("source")
            != "confirmed_geometry"
        ):

            raise ValueError(
                "Invalid playing-area source"
            )

        if not playing_area.get("mask_file"):

            raise ValueError(
                "Field mask path is missing"
            )

        if (
            int(config.get("image_width", 0)) <= 0
            or int(config.get("image_height", 0)) <= 0
        ):

            raise ValueError(
                "Invalid calibration resolution"
            )


    def validate_mask(self):
        """Validate mask dimensions and binary pixel values."""

        if self.mask is None:

            raise RuntimeError(
                f"Cannot load field mask: {self.mask_path}"
            )

        if self.mask.shape != (
            self.height,
            self.width,
        ):

            raise ValueError(
                "Field mask resolution does not match "
                "calibration resolution"
            )

        if not np.all(
            (self.mask == 0) | (self.mask == 255)
        ):

            raise ValueError(
                "Field mask must contain only 0 and 255"
            )

        if not np.any(self.mask):

            raise ValueError(
                "Field mask is empty"
            )


    def validate_frame(self, frame):
        """Ensure video and calibration resolutions match."""

        if frame.shape[:2] != (
            self.height,
            self.width,
        ):

            raise ValueError(
                f"Frame resolution "
                f"{frame.shape[1]}x{frame.shape[0]} "
                f"does not match calibration "
                f"{self.width}x{self.height}"
            )


    @staticmethod
    def ground_contact_point(box):
        """Estimate ground contact from an XYXY bounding box."""

        x1, y1, x2, y2 = map(float, box)

        if not all(
            math.isfinite(v)
            for v in (x1, y1, x2, y2)
        ):

            raise ValueError(
                "Non-finite bounding box coordinates"
            )

        if x2 <= x1 or y2 <= y1:

            raise ValueError(
                "Invalid bounding box dimensions"
            )

        return (
            (x1 + x2) / 2.0,
            y2,
        )


    def contains_point(self, x, y):
        """Check whether an image-coordinate point is inside."""

        if not (
            math.isfinite(x)
            and math.isfinite(y)
        ):

            return False

        x = math.floor(x)
        y = math.floor(y)

        if not (
            0 <= x < self.width
            and 0 <= y < self.height
        ):

            return False

        return bool(
            self.mask[y, x] == 255
        )


    def accepts_box(self, box):
        """Determine whether a person's ground point is inside."""

        try:

            x, y = self.ground_contact_point(box)

        except (ValueError, TypeError):

            return False

        # A clipped detection may end exactly at the
        # lower image boundary.
        if y == self.height:
            y = self.height - 1

        return self.contains_point(x, y)


    def filter_boxes(self, boxes):
        """Return one acceptance flag per bounding box."""

        return np.asarray(
            [
                self.accepts_box(box)
                for box in boxes
            ],
            dtype=bool,
        )