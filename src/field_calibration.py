
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from copy import deepcopy


# ============================================================
# Configuration
# ============================================================

DEFAULT_IMAGE = "outputs/field_inspection/outdoor_original.png"
DEFAULT_OUTPUT = "outputs/field_calibration"

DEFAULT_TOLERANCE = (5, 10, 15)
DEFAULT_KERNEL_SIZE = 31

SAMPLE_SIZE = 7
DEFAULT_BRUSH_SPACING = 20

DEFAULT_REFINE_RADIUS = 50
DEFAULT_REFINE_TOLERANCE = (5, 10, 15)

TOOL_MAGIC_WAND = 0
TOOL_REFINE_BRUSH = 1
TOOL_REFINE_ERASER = 2

from src.field_geometry import (
    DEFAULT_POLYGON_RATIO,
    extract_contours,
    approximate_polygons,
    propose_boundaries,
    initialize_boundaries,
    create_field_mask,
    recalculate_boundary_geometry,
)
POLYGON_RATIO_SCALE = 10000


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






def draw_surface_geometry(
    frame,
    contours,
    polygons,
    show_contours=True,
    show_polygons=True,
):
    """Draw contour and polygon geometry on an image."""

    display = frame.copy()

    if show_contours and contours:

        cv2.drawContours(
            display,
            contours,
            -1,
            (0, 255, 0),
            3,
        )

    if show_polygons and polygons:

        cv2.drawContours(
            display,
            polygons,
            -1,
            (0, 255, 255),
            3,
        )

        for polygon in polygons:

            for vertex in polygon:

                x, y = vertex.ravel()

                cv2.circle(
                    display,
                    (int(x), int(y)),
                    7,
                    (0, 0, 255),
                    -1,
                )

    return display


def create_local_selection(
    hsv,
    points,
    radius,
    tolerance,
):
    """Select locally matching colours around a stroke."""

    height, width = hsv.shape[:2]

    selection = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    tolerance = np.asarray(
        tolerance,
        dtype=np.int16,
    )

    for x, y in points:

        x = int(x)
        y = int(y)

        if not (0 <= x < width and 0 <= y < height):
            continue

        # Define a small region of interest
        x1 = max(0, x - radius)
        y1 = max(0, y - radius)

        x2 = min(width, x + radius + 1)
        y2 = min(height, y + radius + 1)

        roi = hsv[y1:y2, x1:x2]

        # Sample colour at the brush position
        sample = sample_colour(
            hsv,
            x,
            y,
        ).astype(np.int16)

        # Calculate independent local HSV thresholds
        lower = np.clip(
            sample - tolerance,
            [0, 0, 0],
            [179, 255, 255],
        ).astype(np.uint8)

        upper = np.clip(
            sample + tolerance,
            [0, 0, 0],
            [179, 255, 255],
        ).astype(np.uint8)

        # Select matching colours inside ROI
        colour_mask = cv2.inRange(
            roi,
            lower,
            upper,
        )

        # Create circular spatial constraint
        spatial_mask = np.zeros(
            roi.shape[:2],
            dtype=np.uint8,
        )

        local_x = x - x1
        local_y = y - y1

        cv2.circle(
            spatial_mask,
            (local_x, local_y),
            radius,
            255,
            -1,
        )

        # Pixel must satisfy both constraints
        local_mask = cv2.bitwise_and(
            colour_mask,
            spatial_mask,
        )

        # Keep locally connected matching pixels
        local_mask = keep_seeded_components(
            local_mask,
            [(local_x, local_y)],
        )

        # Merge local result into stroke selection
        selection[y1:y2, x1:x2] = cv2.bitwise_or(
            selection[y1:y2, x1:x2],
            local_mask,
        )

    return selection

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

        # Surface geometry state
        self.surface_contours = []
        self.surface_polygons = []

        self.polygon_ratio = DEFAULT_POLYGON_RATIO

        self.contour_latency_ms = 0.0
        self.polygon_latency_ms = 0.0

        self.geometry_dirty = True

        # Local refinement state
        self.active_tool = TOOL_MAGIC_WAND
        self.selected_tool = TOOL_MAGIC_WAND

        # Toolbar configuration
        self.toolbar_height = 105
        self.toolbar_buttons = []

        # Pending application action
        self.pending_action = None

        # Calibration workflow state
        self.calibration_stage = "surface"
        self.selected_boundary = 0

        # Editable boundary geometry
        self.boundary_geometry = None

        # Automatic boundary proposal state
        self.boundary_result = None
        self.boundary_mask = None
        self.boundaries_stale = False

        self.active_local_points = []

        self.active_refine_radius = DEFAULT_REFINE_RADIUS
        self.active_refine_tolerance = DEFAULT_REFINE_TOLERANCE

        # Common chronological stroke history
        self.action_history = []

        # Preserve automatic and corrected masks
        self.automatic_mask = np.zeros(
            (self.height, self.width),
            dtype=np.uint8,
        )

        self.addition_mask = np.zeros_like(
            self.automatic_mask
        )

        self.removal_mask = np.zeros_like(
            self.automatic_mask
        )

        self.dirty = True
        self.latency_ms = 0.0


    def begin_stroke(self, x, y):
        """Begin a calibration stroke in original image coordinates."""

        if self.calibration_stage != "surface":
            return False

        x = int(round(x))
        y = int(round(y))

        if not (0 <= x < self.width and 0 <= y < self.height):
            return False

        self.finish_stroke()

        self.active_tool = self.selected_tool

        if (
            self.active_tool != TOOL_MAGIC_WAND
            and not self.samples
        ):
            print("Use Magic Wand first")
            return False

        self.active_local_points = []

        self.active_refine_radius = max(
            1,
            self.get_setting("Refine radius"),
        )

        self.active_refine_tolerance = tuple(
            self.get_setting(name)
            for name in [
                "Refine H",
                "Refine S",
                "Refine V",
            ]
        )

        self.drawing = True

        self.stroke_start = (
            len(self.samples)
            if self.active_tool == TOOL_MAGIC_WAND
            else None
        )

        self.add_sample(x, y)

        self.last_cursor_point = (x, y)

        self.distance_to_next_sample = max(
            1,
            self.get_setting("Brush spacing"),
        )

        return True


    def move_stroke(self, x, y):
        """Extend an active stroke in original image coordinates."""

        if not self.drawing:
            return

        x = int(round(x))
        y = int(round(y))

        if not (0 <= x < self.width and 0 <= y < self.height):
            return

        self.extend_stroke((x, y))

    def add_sample(self, x, y):
        """Collect a global sample or local stroke position."""

        x = int(round(x))
        y = int(round(y))

        if not (0 <= x < self.width and 0 <= y < self.height):
            return

        if self.active_tool == TOOL_MAGIC_WAND:

            sample = sample_colour(
                self.hsv,
                x,
                y,
            )

            self.samples.append(sample)
            self.points.append((x, y))

        else:

            self.active_local_points.append(
                (x, y)
            )

        self.preview_dirty = True



    def extend_stroke(self, point):
        """Collect regularly spaced samples along a stroke."""

        spacing = max(
            1,
            self.get_setting("Brush spacing"),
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
        """Finalize global or local selection stroke."""

        if not self.drawing:
            return

        self.drawing = False

        if self.active_tool == TOOL_MAGIC_WAND:

            start = self.stroke_start
            end = len(self.samples)

            if start is not None and end > start:

                self.strokes.append(
                    (start, end)
                )

                self.action_history.append({
                    "tool": "magic_wand",
                    "start": start,
                    "end": end,
                })

                print(
                    f"Magic Wand stroke | "
                    f"New samples: {end - start} | "
                    f"Total samples: {end}",
                    flush=True,
                )

                self.dirty = True

        elif self.active_local_points:

            points = list(
                self.active_local_points
            )

            radius = self.active_refine_radius
            tolerance = self.active_refine_tolerance

            selection = create_local_selection(
                self.hsv,
                points,
                radius,
                tolerance,
            )

            tool_name = (
                "refine_brush"
                if self.active_tool == TOOL_REFINE_BRUSH
                else "refine_eraser"
            )

            # Store only the affected region of the mask
            x, y, w, h = cv2.boundingRect(selection)

            if w > 0 and h > 0:

                self.action_history.append({
                    "tool": tool_name,
                    "points": points,
                    "radius": radius,
                    "tolerance": tolerance,
                    "roi": (x, y, w, h),
                    "mask": selection[
                        y:y + h,
                        x:x + w,
                    ].copy(),
                })

                print(
                    f"{tool_name} stroke | "
                    f"Samples: {len(points)} | "
                    f"Radius: {radius} px | "
                    f"Matching pixels: "
                    f"{np.count_nonzero(selection)}",
                    flush=True,
                )

                self.dirty = True

        # Clear temporary stroke state
        self.stroke_start = None
        self.active_local_points = []

        self.last_cursor_point = None
        self.distance_to_next_sample = 0.0

        self.preview_dirty = True


    def draw_header(self):

        header = np.full(
            (48, self.preview_width, 3),
            (35, 35, 35),
            dtype=np.uint8,
        )

        surface = self.calibration_stage == "surface"

        title = (
            "Step 1/2 - Surface Selection"
            if surface
            else "Step 2/2 - Boundary Adjustment"
        )

        cv2.putText(
            header, title, (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (235, 235, 235),
            1, cv2.LINE_AA,
        )

        self.advanced_button_rect = None

        if surface:

            x1 = self.preview_width - 210
            y1 = 6
            x2 = self.preview_width - 8
            y2 = 42

            self.advanced_button_rect = (
                x1, y1, x2, y2
            )

            colour = (
                (105, 85, 55)
                if self.advanced_open
                else (60, 60, 60)
            )

            cv2.rectangle(
                header,
                (x1, y1), (x2, y2),
                colour, -1,
            )

            cv2.putText(
                header,
                "Advanced Settings",
                (x1 + 12, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (235, 235, 235),
                1, cv2.LINE_AA,
            )

        return header


    def draw_toolbar(self):

        self.toolbar_height = 144

        toolbar = np.full(
            (self.toolbar_height,
             self.preview_width, 3),
            (35, 35, 35),
            dtype=np.uint8,
        )

        self.toolbar_buttons = []

        if self.calibration_stage == "surface":

            rows = [
                [
                    ("tool", TOOL_MAGIC_WAND,
                     "Magic Wand"),
                    ("tool", TOOL_REFINE_BRUSH,
                     "Refine Brush"),
                    ("tool", TOOL_REFINE_ERASER,
                     "Refine Eraser"),
                ],
                [
                    ("action", "undo", "Undo"),
                    ("action", "reset", "Reset"),
                    ("action", "save", "Save"),
                    ("action", "quit", "Quit"),
                ],
                [
                    ("action", "generate_boundaries",
                     "Generate Boundaries  >>"),
                ],
            ]

        else:

            rows = [
                [
                    ("boundary", index, f"B{index + 1}")
                    for index in range(4)
                ],
                [
                    ("action", "back_to_surface", "Back"),
                    ("action", "save", "Save"),
                    ("action", "quit", "Quit"),
                ],
            ]

        padding = 8
        gap = 6

        for row_index, buttons in enumerate(rows):

            y1 = 6 + row_index * 46
            y2 = y1 + 40

            button_width = (
                self.preview_width
                - 2 * padding
                - gap * (len(buttons) - 1)
            ) // len(buttons)

            for index, (kind, value, label) in enumerate(
                buttons
            ):

                x1 = padding + index * (
                    button_width + gap
                )

                x2 = x1 + button_width

                selected = (
                    (
                        kind == "tool"
                        and self.selected_tool == value
                    )
                    or (
                        kind == "boundary"
                        and self.selected_boundary == value
                    )
                )

                primary = (
                    value == "generate_boundaries"
                )

                if primary:
                    colour = (80, 140, 35)
                elif selected:
                    colour = (145, 95, 45)
                else:
                    colour = (65, 65, 65)

                cv2.rectangle(
                    toolbar,
                    (x1, y1), (x2, y2),
                    colour, -1,
                )

                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.72 if primary else 0.58
                thickness = 2 if primary else 1

                size, _ = cv2.getTextSize(
                    label, font,
                    font_scale, thickness,
                )

                while (
                    size[0] > button_width - 12
                    and font_scale > 0.35
                ):
                    font_scale -= 0.05

                    size, _ = cv2.getTextSize(
                        label, font,
                        font_scale, thickness,
                    )

                text_x = x1 + (
                    button_width - size[0]
                ) // 2

                text_y = y1 + (
                    40 + size[1]
                ) // 2

                cv2.putText(
                    toolbar,
                    label,
                    (text_x, text_y),
                    font,
                    font_scale,
                    (245, 245, 245),
                    thickness,
                    cv2.LINE_AA,
                )

                self.toolbar_buttons.append({
                    "kind": kind,
                    "value": value,
                    "rect": (x1, y1, x2, y2),
                })

        return toolbar

    def select_boundary(self, index):
        """Select one of the four editable boundaries."""

        if self.calibration_stage != "boundary":
            return

        if not 0 <= index < 4:
            return

        self.selected_boundary = index
        self.preview_dirty = True

        print(
            f"Selected boundary: B{index + 1}",
            flush=True,
        )


    def back_to_surface(self):
        """Return to surface selection without losing data."""

        self.calibration_stage = "surface"
        self.preview_dirty = True

        print("Stage 1: Surface Selection", flush=True)


    def handle_toolbar_click(self, x, y):
        """Handle tool selection and application actions."""

        for button in self.toolbar_buttons:

            x1, y1, x2, y2 = button["rect"]

            if x1 <= x <= x2 and y1 <= y <= y2:

                self.finish_stroke()

                if button["kind"] == "boundary":

                    self.select_boundary(
                        button["value"]
                    )

                    return True

                if button["kind"] == "tool":

                    self.selected_tool = button["value"]

                    names = {
                        TOOL_MAGIC_WAND: "Magic Wand",
                        TOOL_REFINE_BRUSH: "Refine Brush",
                        TOOL_REFINE_ERASER: "Refine Eraser",
                    }

                    print(
                        f"Selected tool: "
                        f"{names[self.selected_tool]}",
                        flush=True,
                    )

                elif button["kind"] == "action":

                    self.pending_action = button["value"]

                self.preview_dirty = True

                return True

        return False


    def on_mouse(self, event, x, y, flags, param):

        header_height = 48

        image_bottom = (
            header_height + self.preview_height
        )

        # Preserve sidebar coordinates and slider dragging.
        if (
            self.active_slider is not None
            or (
                self.advanced_open
                and self.calibration_stage == "surface"
                and x >= self.preview_width
            )
        ):

            self.on_mouse_original(
                event, x, y, flags, param
            )
            return

        # Mouse release must always terminate a brush stroke.
        if event == cv2.EVENT_LBUTTONUP:

            self.finish_stroke()
            return

        # Header interaction.
        if y < header_height:

            rect = getattr(
                self,
                "advanced_button_rect",
                None,
            )

            if (
                event == cv2.EVENT_LBUTTONDOWN
                and rect is not None
            ):

                x1, y1, x2, y2 = rect

                if x1 <= x <= x2 and y1 <= y <= y2:

                    self.finish_stroke()

                    self.pending_action = (
                        "toggle_advanced"
                    )

            return

        # Bottom toolbar interaction.
        if y >= image_bottom:

            toolbar_y = y - image_bottom

            if (
                event == cv2.EVENT_LBUTTONDOWN
                and toolbar_y < self.toolbar_height
            ):

                self.handle_toolbar_click(
                    x, toolbar_y
                )

            return

        # Convert the new image coordinates into the
        # existing mouse handler's coordinate system.
        original_y = (
            y - header_height + self.toolbar_height
        )

        self.on_mouse_original(
            event, x, original_y, flags, param
        )


    def on_mouse_original(self, event, x, y, flags, param):

        if self.active_slider is not None:

            self.handle_sidebar_mouse(
                event,
                x - self.preview_width,
                y,
                flags,
            )

            return

        if (
            self.advanced_open
            and self.calibration_stage == "surface"
            and x >= self.preview_width
        ):

            if self.drawing:

                self.finish_stroke()

                if event != cv2.EVENT_LBUTTONDOWN:
                    return

            self.handle_sidebar_mouse(
                event,
                x - self.preview_width,
                y,
                flags,
            )

            return


        # Finish stroke when mouse button is released
        # Boundary adjustment does not collect
        # surface colour samples or refinement strokes.
        if self.calibration_stage == "boundary":

            if (
                event == cv2.EVENT_LBUTTONDOWN
                and y < self.toolbar_height
            ):
                self.handle_toolbar_click(x, y)

            return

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

        # Handle toolbar interaction
        if 0 <= y < self.toolbar_height:

            if event == cv2.EVENT_LBUTTONDOWN:
                self.handle_toolbar_click(x, y)

            return

        # Convert window coordinates to image coordinates
        y -= self.toolbar_height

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

        if event == cv2.EVENT_LBUTTONDOWN:

            self.begin_stroke(image_x, image_y)

        elif (
            event == cv2.EVENT_MOUSEMOVE
            and self.drawing
            and flags & cv2.EVENT_FLAG_LBUTTON
        ):

            self.move_stroke(image_x, image_y)

    def on_change(self, value):

        self.dirty = True


    def save_window_positions(self):
        """Persist desktop positions of calibration windows."""

        settings = {}

        for key, name in [
            ("calibration", self.window),

        ]:

            try:
                x, y, w, h = cv2.getWindowImageRect(name)

                if w > 0 and h > 0:
                    settings[key] = {
                        "x": int(x),
                        "y": int(y),
                    }

            except cv2.error as error:
                print(f"Cannot read window position: {error}")

        if not settings:
            return

        try:
            self.output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            path = self.output_dir / "ui_settings.json"

            path.write_text(
                json.dumps(settings, indent=4),
                encoding="utf-8",
            )

            print(f"Window positions saved: {path}")

        except OSError as error:
            print(f"Cannot save window positions: {error}")


    def restore_window_positions(self):
        """Restore previously saved desktop positions."""

        path = self.output_dir / "ui_settings.json"

        if not path.exists():
            return

        try:
            settings = json.loads(
                path.read_text(encoding="utf-8")
            )

            for key, name in [
                ("calibration", self.window),
    
            ]:

                position = settings.get(key)

                if position is None:
                    continue

                cv2.moveWindow(
                    name,
                    int(position["x"]),
                    int(position["y"]),
                )

            print("Previous window positions restored")

        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            cv2.error,
        ) as error:

            print(f"Cannot restore window positions: {error}")



    def initialize_settings(self):
        """Initialize calibration settings independently of the GUI."""

        self.advanced_open = False
        self.advanced_group = "brush"
        self.sidebar_width = 340
        self.sidebar_controls = []
        self.active_slider = None

        self.setting_definitions = {
            name: {
                "maximum": int(maximum),
                "callback": callback,
            }
            for name, default, maximum, callback
            in self.setting_specs()
        }

        self.setting_values = {
            name: int(default)
            for name, default, maximum, callback
            in self.setting_specs()
        }


    def create_windows(self):

        self.initialize_settings()

        cv2.namedWindow(
            self.window,
            cv2.WINDOW_AUTOSIZE,
        )

        cv2.setMouseCallback(
            self.window,
            self.on_mouse,
        )

    def setting_specs(self):
        return [
            ('Refine radius', DEFAULT_REFINE_RADIUS, 150, self.on_visibility_change),
            ('Brush spacing', DEFAULT_BRUSH_SPACING, 100, self.on_visibility_change),
            ('Refine H', DEFAULT_REFINE_TOLERANCE[0], 45, self.on_visibility_change),
            ('Refine S', DEFAULT_REFINE_TOLERANCE[1], 100, self.on_visibility_change),
            ('Refine V', DEFAULT_REFINE_TOLERANCE[2], 100, self.on_visibility_change),
            ('H tolerance', DEFAULT_TOLERANCE[0], 90, self.on_change),
            ('S tolerance', DEFAULT_TOLERANCE[1], 255, self.on_change),
            ('V tolerance', DEFAULT_TOLERANCE[2], 255, self.on_change),
            ('CCA', 1, 1, self.on_change),
            ('Closing', 1, 1, self.on_change),
            ('Kernel radius', DEFAULT_KERNEL_SIZE // 2, 50, self.on_change),
            ('Show contours', 1, 1, self.on_visibility_change),
            ('Show polygons', 1, 1, self.on_visibility_change),
            ('Polygon ratio', int(DEFAULT_POLYGON_RATIO * POLYGON_RATIO_SCALE), 200, self.on_geometry_change),
        ]


    def get_setting(self, name):
        return self.setting_values[name]


    def set_setting(self, name, value):

        definition = self.setting_definitions[name]

        value = max(
            0,
            min(definition["maximum"], int(value)),
        )

        if self.setting_values[name] == value:
            return

        self.setting_values[name] = value

        definition["callback"](value)

        self.preview_dirty = True



    def get_settings(self):

        tolerance = [
            self.get_setting("H tolerance"),
            self.get_setting("S tolerance"),
            self.get_setting("V tolerance"),
        ]

        use_cca = bool(
            self.get_setting("CCA")
        )

        use_closing = bool(
            self.get_setting("Closing")
        )

        kernel_radius = self.get_setting("Kernel radius")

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

    
    def apply_local_refinements(self):
        """Combine automatic segmentation with local corrections."""

        self.automatic_mask = self.final_mask.copy()

        self.addition_mask = np.zeros_like(
            self.automatic_mask
        )

        self.removal_mask = np.zeros_like(
            self.automatic_mask
        )

        # Replay refinement actions in chronological order
        for action in self.action_history:

            tool = action["tool"]

            if tool == "magic_wand":
                continue

            x, y, w, h = action["roi"]

            selected = action["mask"] > 0

            add_roi = self.addition_mask[
                y:y + h,
                x:x + w,
            ]

            remove_roi = self.removal_mask[
                y:y + h,
                x:x + w,
            ]

            if tool == "refine_brush":

                add_roi[selected] = 255
                remove_roi[selected] = 0

            elif tool == "refine_eraser":

                remove_roi[selected] = 255
                add_roi[selected] = 0

        # Apply additions
        corrected = cv2.bitwise_or(
            self.automatic_mask,
            self.addition_mask,
        )

        # Apply removals
        corrected = cv2.bitwise_and(
            corrected,
            cv2.bitwise_not(
                self.removal_mask
            ),
        )

        self.final_mask = corrected

        if self.boundary_mask is not None:
            self.boundaries_stale = not np.array_equal(
                self.final_mask,
                self.boundary_mask,
            )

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
            f"Refined mask | "
            f"Coverage: {coverage:.2f}%",
            flush=True,
        )

    def update_contours(self):
        """Extract contours from the latest surface mask."""

        self.apply_local_refinements()
        
        start = time.perf_counter()

        self.surface_contours = extract_contours(
            self.final_mask
        )

        self.contour_latency_ms = (
            time.perf_counter() - start
        ) * 1000


    def update_polygons(self):
        """Approximate the existing surface contours."""

        slider_value = self.get_setting("Polygon ratio")

        self.polygon_ratio = (
            max(1, slider_value)
            / POLYGON_RATIO_SCALE
        )

        start = time.perf_counter()

        self.surface_polygons = approximate_polygons(
            self.surface_contours,
            self.polygon_ratio,
        )

        self.polygon_latency_ms = (
            time.perf_counter() - start
        ) * 1000

        contour_points = sum(
            len(contour)
            for contour in self.surface_contours
        )

        polygon_vertices = sum(
            len(polygon)
            for polygon in self.surface_polygons
        )

        print(
            f"Geometry | "
            f"Contours: {len(self.surface_contours)} | "
            f"Contour points: {contour_points} | "
            f"Polygon vertices: {polygon_vertices} | "
            f"Ratio: {self.polygon_ratio:.4f} | "
            f"Polygon latency: "
            f"{self.polygon_latency_ms:.3f} ms",
            flush=True,
        )


    def on_geometry_change(self, value):
        """Request polygon approximation."""

        self.geometry_dirty = True
        self.preview_dirty = True


    def on_visibility_change(self, value):
        """Refresh visualization only."""
        self.preview_dirty = True


    def generate_boundaries(self):
        """Generate provisional playing-area boundaries."""

        self.finish_stroke()

        if self.dirty:
            self.update_segmentation()
            self.update_contours()

            self.dirty = False
            self.geometry_dirty = True

        if not np.any(self.final_mask):
            print("Select the playing surface first")
            return

        self.boundary_result = propose_boundaries(
            self.final_mask
        )

        self.boundary_mask = self.final_mask.copy()
        self.boundaries_stale = False
        self.preview_dirty = True

        result = self.boundary_result

        self.boundary_geometry = initialize_boundaries(
            result["retained"]
        )

        if self.boundary_geometry is None:

            print(
                "No valid quadrilateral initialized. "
                "Displaying individual proposals."
            )

        else:

            self.calibration_stage = "boundary"
            self.selected_boundary = 0

            print(
                "Stage 2: Boundary Adjustment",
                flush=True,
            )

            geometry = self.boundary_geometry

            print("\n=== Initialized field geometry ===")

            for boundary in geometry["boundaries"]:
                print(
                    f"{boundary['id']} <- "
                    f"L{boundary['source_id']}"
                )

            for index, corner in enumerate(
                geometry["corners"], 1
            ):
                print(
                    f"C{index}: "
                    f"({corner[0]:.2f}, "
                    f"{corner[1]:.2f})"
                )

            print(
                f"Area: "
                f"{geometry['area_px2']:.2f} px²"
            )

            print(
                f"Support score: "
                f"{geometry['support_score']:.4f}"
            )

        print("\n=== Boundary generation ===")
        print(
            "RANSAC candidates:",
            len(result["candidates"]),
        )
        print(
            "Geometrically suppressed:",
            result["geometrically_suppressed"],
        )
        print(
            "Final proposals:",
            len(result["retained"]),
        )
        print(
            "Missing proposals:",
            result["missing_proposals"],
        )
        print(
            f"Fitting latency: "
            f"{result['fitting_latency_ms']:.2f} ms"
        )
        print(
            f"Suppression latency: "
            f"{result['suppression_latency_ms']:.2f} ms"
        )

        for index, line in enumerate(
            result["retained"], 1
        ):
            print(
                f"B{index} | "
                f"Source L{line['id']} | "
                f"Angle: {line['angle_deg']:.2f} deg"
            )

        print("Boundaries are unconfirmed", flush=True)


    def draw_boundary_geometry(self, frame):
        """Draw interconnected boundaries and corners."""

        display = frame.copy()

        if self.boundary_geometry is None:
            return display

        geometry = self.boundary_geometry

        corners = geometry["corners"]

        height, width = display.shape[:2]

        colour = (
            (0, 165, 255)
            if self.boundaries_stale
            else (255, 255, 0)
        )

        def draw_label(label, position):

            x, y = position

            x = max(5, min(width - 70, x))
            y = max(25, min(height - 10, y))

            cv2.putText(
                display,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 0),
                5,
                cv2.LINE_AA,
            )

            cv2.putText(
                display,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                colour,
                2,
                cv2.LINE_AA,
            )


        # Draw each side between adjacent intersections.
        for index, boundary in enumerate(
            geometry["boundaries"]
        ):

            start = np.asarray(
                corners[(index - 1) % 4],
                dtype=np.float64,
            )

            end = np.asarray(
                corners[index],
                dtype=np.float64,
            )

            # Reject extreme coordinates before passing
            # them into OpenCV integer drawing functions.
            if np.max(np.abs([start, end])) > 1e8:
                continue

            p1 = tuple(map(int, np.rint(start)))
            p2 = tuple(map(int, np.rint(end)))

            visible, q1, q2 = cv2.clipLine(
                (0, 0, width, height),
                p1,
                p2,
            )

            if not visible:
                continue

            cv2.line(
                display,
                q1, q2,
                (0, 0, 0),
                8,
                cv2.LINE_AA,
            )

            selected = (
                self.calibration_stage == "boundary"
                and index == self.selected_boundary
            )

            line_colour = (
                (0, 215, 255)
                if selected
                else colour
            )

            cv2.line(
                display,
                q1, q2,
                line_colour,
                6 if selected else 4,
                cv2.LINE_AA,
            )

            midpoint = (
                (q1[0] + q2[0]) // 2,
                (q1[1] + q2[1]) // 2,
            )

            draw_label(
                boundary["id"],
                (midpoint[0] + 8, midpoint[1] - 10),
            )


        # Draw visible corners only.
        virtual_count = 0

        for index, corner in enumerate(corners, 1):

            x, y = corner

            if not (
                0 <= x < width
                and 0 <= y < height
            ):
                virtual_count += 1
                continue

            point = (round(x), round(y))

            cv2.circle(
                display,
                point,
                12,
                (0, 0, 0),
                -1,
                cv2.LINE_AA,
            )

            cv2.circle(
                display,
                point,
                8,
                (0, 215, 255),
                -1,
                cv2.LINE_AA,
            )

            draw_label(
                f"C{index}",
                (point[0] + 15, point[1] + 15),
            )


        status = (
            "Geometry outdated - regenerate"
            if self.boundaries_stale
            else "Field geometry - unconfirmed"
        )

        draw_label(status, (20, 40))

        draw_label(
            f"Virtual corners: {virtual_count}",
            (20, 80),
        )

        return display


    def draw_boundary_proposals(self, frame):
        """Visualize initialized geometry or raw proposals."""

        if self.boundary_geometry is not None:

            return self.draw_boundary_geometry(frame)

        display = frame.copy()

        if self.boundary_result is None:
            return display

        colour = (
            (0, 165, 255)
            if self.boundaries_stale
            else (255, 255, 0)
        )

        for index, line in enumerate(
            self.boundary_result["retained"], 1
        ):

            p1 = tuple(
                np.rint(line["start"]).astype(int)
            )

            p2 = tuple(
                np.rint(line["end"]).astype(int)
            )

            cv2.line(
                display, p1, p2,
                (0, 0, 0), 8, cv2.LINE_AA,
            )

            cv2.line(
                display, p1, p2,
                colour, 4, cv2.LINE_AA,
            )

            midpoint = (
                (p1[0] + p2[0]) // 2,
                (p1[1] + p2[1]) // 2,
            )

            for text_colour, thickness in [
                ((0, 0, 0), 5),
                (colour, 2),
            ]:
                cv2.putText(
                    display,
                    f"B{index}",
                    midpoint,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    text_colour,
                    thickness,
                    cv2.LINE_AA,
                )

        status = (
            "Boundaries outdated - regenerate"
            if self.boundaries_stale
            else "Automatic boundaries - unconfirmed"
        )

        for text_colour, thickness in [
            ((0, 0, 0), 5),
            (colour, 2),
        ]:
            cv2.putText(
                display,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                text_colour,
                thickness,
                cv2.LINE_AA,
            )

        return display



    def draw_advanced_settings(self, height):

        width = self.sidebar_width

        panel = np.full(
            (height, width, 3),
            (42, 42, 42),
            dtype=np.uint8,
        )

        self.sidebar_controls = []

        def text(label, x, y, scale=0.48):

            cv2.putText(
                panel,
                str(label),
                (int(x), int(y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )

        text("Advanced Settings", 12, 23, 0.62)

        # Vertically stacked preview images
        preview_width = width - 24

        preview_height = min(
            round(
                self.height
                * preview_width
                / self.width
            ),
            max(1, (height - 420) // 2),
        )

        previews = [
            (
                "Final mask",
                cv2.cvtColor(
                    self.final_mask,
                    cv2.COLOR_GRAY2BGR,
                ),
                cv2.INTER_NEAREST,
            ),
            (
                "Field overlay",
                self.overlay,
                cv2.INTER_AREA,
            ),
        ]

        y = 44

        for label, image, interpolation in previews:

            text(label, 12, y)

            y += 7

            # Preserve the image aspect ratio
            scale = min(
                preview_width / image.shape[1],
                preview_height / image.shape[0],
            )

            w = max(1, round(image.shape[1] * scale))
            h = max(1, round(image.shape[0] * scale))

            preview = cv2.resize(
                image,
                (w, h),
                interpolation=interpolation,
            )

            left = (width - w) // 2

            panel[y:y+h, left:left+w] = preview

            y += h + 22

        groups = [
            (
                "brush",
                "Brush & refinement",
                [
                    "Refine radius",
                    "Brush spacing",
                    "Refine H",
                    "Refine S",
                    "Refine V",
                ],
            ),
            (
                "hsv",
                "HSV segmentation",
                [
                    "H tolerance",
                    "S tolerance",
                    "V tolerance",
                ],
            ),
            (
                "mask",
                "Mask processing",
                [
                    "CCA",
                    "Closing",
                    "Kernel radius",
                ],
            ),
            (
                "geometry",
                "Geometry visualization",
                [
                    "Show contours",
                    "Show polygons",
                    "Polygon ratio",
                ],
            ),
        ]

        for key, label, names in groups:

            opened = self.advanced_group == key

            rect = (10, y, width - 10, y + 28)

            cv2.rectangle(
                panel,
                rect[:2],
                rect[2:],
                (90, 90, 90) if opened
                else (65, 65, 65),
                -1,
            )

            text(
                ("- " if opened else "+ ") + label,
                18,
                y + 19,
            )

            self.sidebar_controls.append({
                "kind": "group",
                "value": key,
                "rect": rect,
            })

            y += 34

            if not opened:
                continue

            for name in names:

                maximum = self.setting_definitions[
                    name
                ]["maximum"]

                value = self.get_setting(name)

                if maximum == 1:

                    rect = (
                        12, y,
                        width - 12, y + 29,
                    )

                    cv2.rectangle(
                        panel,
                        (14, y + 5),
                        (34, y + 25),
                        (
                            (70, 180, 90)
                            if value
                            else (100, 100, 100)
                        ),
                        -1,
                    )

                    text(name, 44, y + 21)

                    self.sidebar_controls.append({
                        "kind": "toggle",
                        "value": name,
                        "rect": rect,
                    })

                    y += 34
                    continue

                text(name, 14, y + 13)

                text(
                    value,
                    width - 55,
                    y + 13,
                )

                x1 = 22
                x2 = width - 22
                cy = y + 30

                cx = round(
                    x1
                    + (x2 - x1)
                    * value / maximum
                )

                cv2.line(
                    panel,
                    (x1, cy),
                    (x2, cy),
                    (90, 90, 90),
                    8,
                    cv2.LINE_AA,
                )

                cv2.line(
                    panel,
                    (x1, cy),
                    (cx, cy),
                    (190, 130, 55),
                    8,
                    cv2.LINE_AA,
                )

                cv2.circle(
                    panel,
                    (cx, cy),
                    10,
                    (235, 235, 235),
                    -1,
                    cv2.LINE_AA,
                )

                self.sidebar_controls.append({
                    "kind": "slider",
                    "value": name,
                    "rect": (
                        x1, cy - 14,
                        x2, cy + 14,
                    ),
                })

                y += 48

        return panel


    def handle_sidebar_mouse(self, event, x, y, flags):

        def apply_slider(control):

            name = control["value"]

            x1, _, x2, _ = control["rect"]

            fraction = np.clip(
                (x - x1) / max(1, x2 - x1),
                0.0,
                1.0,
            )

            maximum = self.setting_definitions[
                name
            ]["maximum"]

            self.set_setting(
                name,
                round(fraction * maximum),
            )

        if event == cv2.EVENT_LBUTTONUP:

            self.active_slider = None
            return

        if (
            event == cv2.EVENT_MOUSEMOVE
            and self.active_slider is not None
        ):

            if flags & cv2.EVENT_FLAG_LBUTTON:
                apply_slider(self.active_slider)
            else:
                self.active_slider = None

            return

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        for control in self.sidebar_controls:

            x1, y1, x2, y2 = control["rect"]

            if not (
                x1 <= x <= x2
                and y1 <= y <= y2
            ):
                continue

            kind = control["kind"]
            value = control["value"]

            if kind == "group":

                self.advanced_group = (
                    None
                    if self.advanced_group == value
                    else value
                )

            elif kind == "toggle":

                self.set_setting(
                    value,
                    1 - self.get_setting(value),
                )

            elif kind == "slider":

                self.active_slider = control
                apply_slider(control)

            self.preview_dirty = True
            return


    def toggle_advanced_settings(self):

        self.finish_stroke()

        if self.calibration_stage != "surface":
            return

        self.advanced_open = not self.advanced_open
        self.active_slider = None
        self.preview_dirty = True



    def draw_extended_geometry(self):
        """Display complete field geometry, including virtual corners."""

        geometry = self.boundary_geometry

        canvas_width = self.preview_width
        canvas_height = self.preview_height

        canvas = np.full(
            (canvas_height, canvas_width, 3),
            (35, 35, 35),
            dtype=np.uint8,
        )

        points = np.asarray(
            geometry["corners"],
            dtype=np.float64,
        )

        if (
            points.shape != (4, 2)
            or not np.all(np.isfinite(points))
        ):

            cv2.putText(
                canvas,
                "Invalid boundary geometry",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 100, 255),
                2,
                cv2.LINE_AA,
            )

            return canvas

        # ====================================================
        # 1. Bounding box including camera and virtual geometry
        # ====================================================

        min_x = min(0.0, float(points[:, 0].min()))
        min_y = min(0.0, float(points[:, 1].min()))

        max_x = max(
            float(self.width - 1),
            float(points[:, 0].max()),
        )

        max_y = max(
            float(self.height - 1),
            float(points[:, 1].max()),
        )

        span_x = max(1.0, max_x - min_x)
        span_y = max(1.0, max_y - min_y)

        # Reserve space for corner labels and status text.
        margin = 44
        status_height = 30

        available_width = max(
            1, canvas_width - 2 * margin
        )

        available_height = max(
            1,
            canvas_height
            - 2 * margin
            - status_height,
        )

        # ====================================================
        # 2. Uniform image-to-canvas transformation
        # ====================================================

        scale = min(
            available_width / span_x,
            available_height / span_y,
        )

        offset_x = (
            (canvas_width - span_x * scale) / 2
            - min_x * scale
        )

        offset_y = (
            (
                canvas_height
                - status_height
                - span_y * scale
            ) / 2
            - min_y * scale
        )

        self.geometry_view_transform = {
            "scale": float(scale),
            "offset_x": float(offset_x),
            "offset_y": float(offset_y),
        }

        def transform(point):

            x, y = point

            return (
                int(round(x * scale + offset_x)),
                int(round(y * scale + offset_y)),
            )

        # ====================================================
        # 3. Background grid
        # ====================================================

        for x in range(0, canvas_width, 32):

            cv2.line(
                canvas,
                (x, 0),
                (x, canvas_height - 1),
                (45, 45, 45),
                1,
            )

        for y in range(0, canvas_height, 32):

            cv2.line(
                canvas,
                (0, y),
                (canvas_width - 1, y),
                (45, 45, 45),
                1,
            )

        # ====================================================
        # 4. Render original camera frame
        # ====================================================

        transform_matrix = np.array([
            [scale, 0.0, offset_x],
            [0.0, scale, offset_y],
        ], dtype=np.float64)

        cv2.warpAffine(
            self.frame,
            transform_matrix,
            (canvas_width, canvas_height),
            dst=canvas,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_TRANSPARENT,
        )

        frame_start = transform((0, 0))

        frame_end = transform((
            self.width - 1,
            self.height - 1,
        ))

        cv2.rectangle(
            canvas,
            frame_start,
            frame_end,
            (170, 170, 170),
            1,
        )

        cv2.putText(
            canvas,
            "Camera frame",
            (
                frame_start[0],
                max(16, frame_start[1] - 8),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        # ====================================================
        # 5. Draw all four complete boundaries
        # ====================================================

        canvas_points = [
            transform(point)
            for point in points
        ]

        for i in range(4):

            p1 = canvas_points[(i - 1) % 4]
            p2 = canvas_points[i]

            selected = (
                i == self.selected_boundary
            )

            colour = (
                (0, 215, 255)
                if selected
                else (255, 220, 0)
            )

            thickness = 3 if selected else 2

            cv2.line(
                canvas,
                p1,
                p2,
                colour,
                thickness,
                cv2.LINE_AA,
            )

            midpoint = (
                (p1[0] + p2[0]) // 2,
                (p1[1] + p2[1]) // 2,
            )

            cv2.putText(
                canvas,
                f"B{i + 1}",
                (midpoint[0] + 8, midpoint[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                colour,
                2,
                cv2.LINE_AA,
            )

        # ====================================================
        # 6. Visible and virtual corners
        # ====================================================

        virtual_count = 0

        for i, (x, y) in enumerate(points):

            virtual = not (
                0 <= x < self.width
                and 0 <= y < self.height
            )

            if virtual:
                virtual_count += 1

            colour = (
                (0, 150, 255)
                if virtual
                else (0, 255, 255)
            )

            position = canvas_points[i]

            cv2.circle(
                canvas,
                position,
                6,
                colour,
                -1,
                cv2.LINE_AA,
            )

            cv2.circle(
                canvas,
                position,
                7,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            label = f"C{i + 1}"

            if virtual:
                label += " (V)"

            font = cv2.FONT_HERSHEY_SIMPLEX

            size, _ = cv2.getTextSize(
                label, font, 0.45, 1
            )

            label_x = min(
                max(4, position[0] + 9),
                canvas_width - size[0] - 4,
            )

            label_y = max(
                15,
                position[1] - 10,
            )

            cv2.putText(
                canvas,
                label,
                (label_x, label_y),
                font,
                0.45,
                colour,
                1,
                cv2.LINE_AA,
            )

        # ====================================================
        # 7. Geometry status
        # ====================================================

        status = (
            f"Virtual corners: {virtual_count}/4"
            f" | Scale: {scale:.3f}"
            f" | Geometry unconfirmed"
        )

        cv2.putText(
            canvas,
            status,
            (10, canvas_height - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        return canvas


    def render_canvas(self, full_resolution=False):
        """Generate the calibration canvas independently of the GUI."""

        display = self.frame.copy()

        for point in self.points:

            cv2.circle(
                display,
                point,
                7,
                (0, 0, 255),
                -1,
            )

        # Display local refinement strokes
        local_actions = [
            action
            for action in self.action_history
            if action["tool"] != "magic_wand"
        ]

        if self.drawing and self.active_local_points:

            local_actions.append({
                "tool": (
                    "refine_brush"
                    if self.active_tool == TOOL_REFINE_BRUSH
                    else "refine_eraser"
                ),
                "points": self.active_local_points,
                "radius": self.active_refine_radius,
            })

        for action in local_actions:

            points = action["points"]

            colour = (
                (255, 180, 0)
                if action["tool"] == "refine_brush"
                else (0, 0, 255)
            )

            if len(points) > 1:

                polyline = np.array(
                    points,
                    dtype=np.int32,
                ).reshape(-1, 1, 2)

                cv2.polylines(
                    display,
                    [polyline],
                    False,
                    colour,
                    4,
                    cv2.LINE_AA,
                )

            for point in points:

                cv2.circle(
                    display,
                    point,
                    4,
                    colour,
                    -1,
                )

        # Show local search radius while drawing
        if (
            self.drawing
            and self.active_local_points
        ):

            cv2.circle(
                display,
                self.active_local_points[-1],
                self.active_refine_radius,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Geometry visibility settings
        show_contours = bool(
            self.get_setting("Show contours")
        )

        show_polygons = bool(
            self.get_setting("Show polygons")
        )

        # Draw geometry on the sampling image
        display = draw_surface_geometry(
            display,
            self.surface_contours,
            self.surface_polygons,
            show_contours=show_contours,
            show_polygons=show_polygons,
        )

        display = self.draw_boundary_proposals(
            display
        )

        # Boundary adjustment uses the extended canvas
        if (
            self.calibration_stage == "boundary"
            and self.boundary_geometry is not None
        ):

            return self.draw_extended_geometry()

        # Downscale only when full resolution is not required
        if not full_resolution:

            display = cv2.resize(
                display,
                (self.preview_width, self.preview_height),
            )

        return display

    def render(self):
        """Compose and display the legacy OpenCV interface."""

        display = self.render_canvas()

        header = self.draw_header()
        toolbar = self.draw_toolbar()

        display = np.vstack([
            header,
            display,
            toolbar,
        ])

        if (
            self.advanced_open
            and self.calibration_stage == "surface"
        ):

            target_height = max(
                display.shape[0],
                750,
            )

            padding = target_height - display.shape[0]

            if padding > 0:

                display = cv2.copyMakeBorder(
                    display,
                    0, padding, 0, 0,
                    cv2.BORDER_CONSTANT,
                    value=(40, 40, 40),
                )

            sidebar = self.draw_advanced_settings(
                target_height
            )

            display = np.hstack([
                display,
                sidebar,
            ])

        cv2.imshow(self.window, display)



    def undo_sample(self):
        """Undo the most recent stroke of any tool."""

        self.finish_stroke()

        if not self.action_history:
            return

        action = self.action_history.pop()

        tool = action["tool"]

        if tool == "magic_wand":

            start = action["start"]
            end = action["end"]

            del self.samples[start:end]
            del self.points[start:end]

            if self.strokes:
                self.strokes.pop()

        self.dirty = True
        self.preview_dirty = True

        print(
            f"Undo: {tool} | "
            f"Remaining actions: "
            f"{len(self.action_history)}",
            flush=True,
        )


    def reset_samples(self):
        """Clear automatic selection and local corrections."""

        self.samples.clear()
        self.points.clear()
        self.strokes.clear()

        self.action_history.clear()
        self.active_local_points.clear()

        self.automatic_mask.fill(0)
        self.addition_mask.fill(0)
        self.removal_mask.fill(0)

        self.drawing = False
        self.stroke_start = None

        self.last_cursor_point = None
        self.distance_to_next_sample = 0.0

        self.dirty = True
        self.geometry_dirty = True
        self.preview_dirty = True

        self.boundary_result = None
        self.boundary_geometry = None
        self.calibration_stage = "surface"
        self.selected_boundary = 0
        self.boundary_mask = None
        self.boundaries_stale = False

        print("All selections and refinements reset")

    def confirm_geometry(self):
        """Validate and confirm the authoritative playing area."""

        if self.boundary_geometry is None:

            print("No geometry to confirm")
            return False

        if self.boundaries_stale:

            print("Geometry is outdated")
            return False

        geometry = deepcopy(
            self.boundary_geometry
        )

        if not recalculate_boundary_geometry(
            geometry
        ):

            print("Invalid quadrilateral")
            return False

        try:

            field_mask = create_field_mask(
                geometry,
                self.frame.shape,
            )

        except ValueError as error:

            print(f"Invalid field mask: {error}")
            return False

        if not np.any(field_mask):

            print("No visible playing area")
            return False

        geometry["confirmed"] = True

        self.boundary_geometry = geometry

        self.preview_dirty = True

        coverage = (
            np.count_nonzero(field_mask)
            / field_mask.size * 100
        )

        print("\n=== Confirmed field geometry ===")

        print(
            f"Geometry area: "
            f"{geometry['area_px2']:.2f} px²"
        )

        print(
            f"Visible field coverage: "
            f"{coverage:.2f}%"
        )

        return True

    def save_calibration(self):

        self.finish_stroke()

        if (
            not self.samples
            and self.boundary_geometry is None
        ):

            print("No calibration data to save")
            return

        # Ensure segmentation reflects current settings
        if self.dirty:
            self.update_segmentation()
            self.update_contours()

            self.dirty = False
            self.geometry_dirty = True

        # Ensure geometry reflects current settings
        if self.geometry_dirty:
            self.update_polygons()
            self.geometry_dirty = False

        self.preview_dirty = True

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Geometry visualizations
        contour_overlay = draw_surface_geometry(
            self.frame,
            self.surface_contours,
            self.surface_polygons,
            show_contours=True,
            show_polygons=False,
        )

        polygon_overlay = draw_surface_geometry(
            self.frame,
            self.surface_contours,
            self.surface_polygons,
            show_contours=False,
            show_polygons=True,
        )

        # Save all calibration images
        images = {
            "original.png": self.frame,
            "hsv_mask.png": self.raw_mask,
            "cca_mask.png": self.cca_mask,
            "automatic_mask.png": self.automatic_mask,
            "addition_mask.png": self.addition_mask,
            "removal_mask.png": self.removal_mask,
            "final_mask.png": self.final_mask,
            "overlay.png": self.overlay,
            "contour_overlay.png": contour_overlay,
            "polygon_overlay.png": polygon_overlay,
        }

        if (
            self.boundary_result is not None
            or self.boundary_geometry is not None
        ):
            images["boundary_overlay.png"] = (
                self.draw_boundary_proposals(self.frame)
            )
        else:
            old_overlay = (
                self.output_dir / "boundary_overlay.png"
            )
            if old_overlay.exists():
                old_overlay.unlink()

        if self.boundary_geometry is not None:

            images["extended_geometry.png"] = (
                self.draw_extended_geometry()
            )

        else:

            (
                self.output_dir / "extended_geometry.png"
            ).unlink(missing_ok=True)

        geometry_confirmed = bool(
            self.boundary_geometry is not None
            and self.boundary_geometry.get(
                "confirmed", False
            )
            and not self.boundaries_stale
        )

        field_mask = None

        if geometry_confirmed:

            field_mask = create_field_mask(
                self.boundary_geometry,
                self.frame.shape,
            )

            images["field_mask.png"] = field_mask

            images["field_overlay.png"] = (
                create_overlay(
                    self.frame,
                    field_mask,
                )
            )

        else:

            # Remove obsolete authoritative exports.
            for filename in [
                "field_mask.png",
                "field_overlay.png",
            ]:

                (
                    self.output_dir / filename
                ).unlink(missing_ok=True)

        for filename, image in images.items():

            path = self.output_dir / filename

            if not cv2.imwrite(str(path), image):
                raise RuntimeError(
                    f"Cannot save image: {path}"
                )

        config = {
            "schema_version": 7,

            "boundary_geometry": {
                "confirmed": geometry_confirmed,
                "outdated": self.boundaries_stale,
                "proposal_result": self.boundary_result,
                "initialized_geometry": self.boundary_geometry,
            },
            "playing_area": {
                "confirmed": geometry_confirmed,
                "source": (
                    "confirmed_geometry"
                    if geometry_confirmed
                    else None
                ),
                "mask_file": (
                    "field_mask.png"
                    if geometry_confirmed
                    else None
                ),
                "coverage_percent": (
                    float(
                        np.count_nonzero(field_mask)
                        / field_mask.size * 100
                    )
                    if field_mask is not None
                    else None
                ),
            },
            "reference_image": str(self.image_path),
            "image_width": self.width,
            "image_height": self.height,

            # Colour sampling
            "colour_space": "HSV",
            "sample_size": SAMPLE_SIZE,
            "threshold_method": "sample_range",
            "selection_method": "click_and_brush",

            "brush_spacing": max(
                1,
                self.get_setting("Brush spacing"),
            ),

            "strokes": [
                {
                    "start_index": start,
                    "end_index_exclusive": end,
                    "sample_count": end - start,
                }
                for start, end in self.strokes
            ],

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

            "lower_hsv": (
                self.lower.tolist()
                if self.lower is not None
                else None
            ),

            "upper_hsv": (
                self.upper.tolist()
                if self.upper is not None
                else None
            ),

            # Segmentation settings
            "settings": self.get_settings(),
            "connectivity": 8,
            "component_selection": "sample_seeded",
            "seed_radius": 3,

            "processing_order": [
                "adaptive_hsv",
                "closing",
                "seeded_cca",
                "local_refinement",
                "contour_extraction",
                "polygon_approximation",
            ],

            "morphology": "closing",
            "kernel_shape": "rectangular",

            "mask_coverage_percent": (
                np.count_nonzero(self.final_mask)
                / self.final_mask.size
                * 100
            ),

            "segmentation_latency_ms": self.latency_ms,


            "local_refinement": {

                "algorithm": "local_hsv_seeded_cca",

                "default_radius": DEFAULT_REFINE_RADIUS,

                "default_tolerance": list(
                    DEFAULT_REFINE_TOLERANCE
                ),

                "action_count": len(
                    self.action_history
                ),

                "addition_pixels": int(
                    np.count_nonzero(
                        self.addition_mask
                    )
                ),

                "removal_pixels": int(
                    np.count_nonzero(
                        self.removal_mask
                    )
                ),

                "actions": [
                    {
                        key: value
                        for key, value in action.items()
                        if key != "mask"
                    }
                    for action in self.action_history
                ],
            },

            # Surface geometry
            "surface_geometry": {

                "coordinate_system": "image_pixels",
                "contour_retrieval": "external",
                "contour_chain_approximation": "simple",
                "polygon_algorithm": "Douglas-Peucker",
                "polygon_ratio": self.polygon_ratio,

                "contour_count": len(
                    self.surface_contours
                ),

                "contour_point_count": sum(
                    len(contour)
                    for contour in self.surface_contours
                ),

                "polygon_vertex_count": sum(
                    len(polygon)
                    for polygon in self.surface_polygons
                ),

                "contour_latency_ms": (
                    self.contour_latency_ms
                ),

                "polygon_latency_ms": (
                    self.polygon_latency_ms
                ),

                "contours": [
                    contour.reshape(-1, 2).tolist()
                    for contour in self.surface_contours
                ],

                "polygons": [
                    polygon.reshape(-1, 2).tolist()
                    for polygon in self.surface_polygons
                ],
            },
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
        print("Select tools using the toolbar")
        print("Click and drag: Draw sampling stroke")
        print("U: Undo last stroke")
        print("R: Reset all selections")
        print("S: Save calibration")
        print("Q: Quit")
        print("-------------------------\n")

        keyboard_actions = {
            ord("q"): "quit",
            ord("u"): "undo",
            ord("r"): "reset",
            ord("s"): "save",
            ord("b"): "generate_boundaries",
            ord("a"): "back_to_surface",
            ord("A"): "back_to_surface",
            ord("B"): "generate_boundaries",
            ord("Q"): "quit",
            ord("U"): "undo",
            ord("R"): "reset",
            ord("S"): "save",
        }

        try:

            self.create_windows()

            self.render()
            cv2.waitKey(100)
            self.restore_window_positions()


            while True:

                # Stage 1: Surface segmentation
                if self.dirty and not self.drawing:

                    self.update_segmentation()
                    self.update_contours()

                    self.dirty = False
                    self.geometry_dirty = True
                    self.preview_dirty = True

                # Stage 2: Polygon approximation
                if (
                    self.geometry_dirty
                    and not self.drawing
                ):

                    self.update_polygons()

                    self.geometry_dirty = False
                    self.preview_dirty = True

                # Stage 3: Visualization
                if self.preview_dirty:

                    self.render()

                    self.preview_dirty = False

                # Stage 4: Collect keyboard input
                key = cv2.waitKey(20) & 0xFF

                if key in keyboard_actions:
                    self.pending_action = keyboard_actions[key]

                # Stage 5: Process mouse and keyboard actions
                action = self.pending_action
                self.pending_action = None

                if action is not None:

                    print(
                        f"Action requested: {action}",
                        flush=True,
                    )

                if action == "quit":
                    break

                elif action == "toggle_advanced":

                    self.toggle_advanced_settings()

                elif action == "back_to_surface":
                    self.back_to_surface()

                elif action == "undo":

                    if self.calibration_stage != "surface":
                        continue
                    self.undo_sample()

                elif action == "reset":

                    if self.calibration_stage != "surface":
                        continue
                    self.reset_samples()

                elif action == "generate_boundaries":

                    if self.calibration_stage != "surface":
                        continue
                    self.generate_boundaries()

                elif action == "save":
                    self.save_calibration()

        finally:

            self.save_window_positions()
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
