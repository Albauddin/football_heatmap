import sys
import math

import cv2

from PySide6.QtCore import Qt, QEvent, QTimer, QSize
from PySide6.QtGui import (
    QImage,
    QPixmap,
    QColor,
    QIcon,
)
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QGraphicsView,
    QGraphicsScene,
    QVBoxLayout,
    QHBoxLayout,
    QButtonGroup,
    QToolButton,
    QSizePolicy,
    QScrollArea,
    QSlider,
    QCheckBox,
    QToolBox,
)

from src.field_calibration import (
    FieldCalibration,
    parse_args,
    TOOL_MAGIC_WAND,
    TOOL_REFINE_BRUSH,
    TOOL_REFINE_ERASER,
)

from src.field_geometry import (
    initialize_editable_geometry,
    adjust_boundary,
)

from PySide6.QtCore import QRectF
from PySide6.QtGui import QPen, QBrush, QPainter, QFont
from PySide6.QtWidgets import QGraphicsItem

from src.field_geometry import (
    initialize_editable_geometry,
    adjust_boundary,
    initialize_manual_geometry,
)
from PySide6.QtWidgets import QMessageBox

# ============================================================
# SVG icons
# ============================================================

ICONS = {
    "pan": """
        <path d="M18 11V7a2 2 0 0 0-4 0v3
                 M14 10V4a2 2 0 0 0-4 0v6
                 M10 10V6a2 2 0 0 0-4 0v9
                 l-2-2a2 2 0 0 0-3 3l5 6
                 h10a6 6 0 0 0 6-6v-5
                 a2 2 0 0 0-4 0z"/>
    """,
    "wand": """
        <path d="m15 4 5 5L8 21l-5-5z"/>
        <path d="m12 7 5 5"/>
        <path d="M5 3v4M3 5h4M19 15v4M17 17h4"/>
    """,
    "brush": """
        <path d="m14 6 4-4 4 4-4 4-7 7-4-4z"/>
        <path d="M7 13c-5 0-3 6-5 8
                 6 0 9-2 9-5"/>
    """,
    "eraser": """
        <path d="m7 21-5-5a2 2 0 0 1 0-3
                 L13 2l9 9-10 10z"/>
        <path d="m6 9 9 9M12 21h10"/>
    """,
    "undo": """
        <path d="M9 14 3 8l6-6"/>
        <path d="M3 8h12a6 6 0 0 1 0 12h-2"/>
    """,
    "reset": """
        <path d="M3 11a9 9 0 1 1 2 7"/>
        <path d="M3 3v8h8"/>
    """,
    "save": """
        <path d="M4 3h13l4 4v14H3V3z"/>
        <path d="M7 3v7h10V3M7 21v-7h10v7"/>
    """,
    "quit": """
        <path d="M10 17l5-5-5-5M15 12H3"/>
        <path d="M14 3h7v18h-7"/>
    """,
    "zoom_in": """
        <circle cx="10" cy="10" r="7"/>
        <path d="m15 15 6 6M7 10h6M10 7v6"/>
    """,
    "zoom_out": """
        <circle cx="10" cy="10" r="7"/>
        <path d="m15 15 6 6M7 10h6"/>
    """,
    "fit": """
        <path d="M3 9V3h6M15 3h6v6
                 M21 15v6h-6M9 21H3v-6"/>
    """,
    "settings": """
        <circle cx="12" cy="12" r="4"/>
        <path d="M12 2v3M12 19v3M2 12h3M19 12h3
                 M5 5l2 2M17 17l2 2
                 M5 19l2-2M17 7l2-2"/>
    """,
    "generate": """
        <path d="M3 8V3h5M16 3h5v5
                 M21 16v5h-5M8 21H3v-5"/>
        <path d="m7 8 10-1 2 10-13 1z"/>
    """,
}


def make_icon(name, colour="#eeeeee"):

    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg"
         width="24" height="24"
         viewBox="0 0 24 24"
         fill="none"
         stroke="{colour}"
         stroke-width="1.8"
         stroke-linecap="round"
         stroke-linejoin="round">

        {ICONS[name]}

    </svg>
    """

    pixmap = QPixmap()

    if not pixmap.loadFromData(
        svg.encode("utf-8"), "SVG"
    ):
        print(f"Cannot load icon: {name}")

    return QIcon(pixmap)


# ============================================================
# Image conversion
# ============================================================

def to_pixmap(image):

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    height, width, _ = rgb.shape

    qimage = QImage(
        rgb.data,
        width,
        height,
        rgb.strides[0],
        QImage.Format.Format_RGB888,
    )

    return QPixmap.fromImage(qimage.copy())


# ============================================================
# Independent calibration viewport
# ============================================================

class CalibrationView(QGraphicsView):

    def __init__(self, scene, window):

        super().__init__(scene)

        self.setRenderHint(
            QPainter.RenderHint.Antialiasing,
            True,
        )

        self.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            True,
        )

        self.calibration_window = window
        self.calibration = window.calibration

        self.pan_mode = True

        self.last_pinch_scale = 1.0

        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )

        self.setBackgroundBrush(
            QColor(35, 35, 35)
        )

        self.viewport().grabGesture(
            Qt.GestureType.PinchGesture
        )

        self.viewport().setAttribute(
            Qt.WidgetAttribute.WA_AcceptTouchEvents,
            True,
        )

        self.setMinimumHeight(300)

        self.set_pan_mode(True)

    # --------------------------------------------------------
    # Navigation
    # --------------------------------------------------------

    def set_pan_mode(self, enabled):

        self.pan_mode = enabled

        if enabled:

            self.setDragMode(
                QGraphicsView.DragMode.ScrollHandDrag
            )

            self.viewport().setCursor(
                Qt.CursorShape.OpenHandCursor
            )

        else:

            self.setDragMode(
                QGraphicsView.DragMode.NoDrag
            )

            self.viewport().setCursor(
                Qt.CursorShape.CrossCursor
            )

    def zoom_by(self, factor):

        current = self.transform().m11()

        target = current * factor

        if 0.02 <= target <= 20.0:
            self.scale(factor, factor)

    def wheelEvent(self, event):

        delta = event.angleDelta().y()

        if delta:

            self.zoom_by(
                math.pow(1.15, delta / 120)
            )

        event.accept()

    def fit_canvas(self):

        self.resetTransform()

        self.fitInView(
            self.scene().sceneRect(),
            Qt.AspectRatioMode.KeepAspectRatio,
        )

    def viewportEvent(self, event):

        if event.type() == QEvent.Type.Gesture:

            gesture = event.gesture(
                Qt.GestureType.PinchGesture
            )

            if gesture:

                if (
                    gesture.state()
                    == Qt.GestureState.GestureStarted
                ):
                    self.last_pinch_scale = 1.0

                current = gesture.totalScaleFactor()

                if self.last_pinch_scale > 0:

                    factor = (
                        current / self.last_pinch_scale
                    )

                    self.zoom_by(factor)

                self.last_pinch_scale = current

                event.accept(gesture)

                return True

        if event.type() == QEvent.Type.NativeGesture:

            if (
                event.gestureType()
                == Qt.NativeGestureType.ZoomNativeGesture
            ):

                self.zoom_by(
                    max(0.1, 1.0 + event.value())
                )

                event.accept()

                return True

        return super().viewportEvent(event)

    # --------------------------------------------------------
    # Image-coordinate mapping
    # --------------------------------------------------------

    def image_point(self, event):

        point = self.mapToScene(
            event.position().toPoint()
        )

        return (
            math.floor(point.x()),
            math.floor(point.y()),
        )

    # --------------------------------------------------------
    # Stroke interaction
    # --------------------------------------------------------

    def mousePressEvent(self, event):

        if self.pan_mode:

            super().mousePressEvent(event)
            return

        if event.button() == Qt.MouseButton.LeftButton:

            x, y = self.image_point(event)

            self.calibration.begin_stroke(x, y)

            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):

        if self.pan_mode:

            super().mouseMoveEvent(event)
            return

        if self.calibration.drawing:

            if event.buttons() & Qt.MouseButton.LeftButton:

                x, y = self.image_point(event)

                self.calibration.move_stroke(x, y)

            else:

                self.calibration.finish_stroke()

            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):

        if self.pan_mode:

            super().mouseReleaseEvent(event)
            return

        if event.button() == Qt.MouseButton.LeftButton:

            self.calibration.finish_stroke()

            event.accept()
            return

        super().mouseReleaseEvent(event)


# ============================================================
# Main calibration window
# ============================================================

class CalibrationWindow(QWidget):

    def __init__(self, calibration):

        super().__init__()

        self.calibration = calibration

        self.calibration.initialize_settings()

        self.calibration.set_setting(
            "Refine radius", 25
        )

        self.setWindowTitle(
            "Football Heatmap - Field Calibration"
        )

        self.resize(1100, 800)

        self.geometry_items = []
        self.native_geometry_active = False
        self.geometry_fit_rect = None

        self.create_interface()
        self.apply_style()

        self.process_updates()

        QTimer.singleShot(
            0, self.view.fit_canvas
        )

        # Process dirty state and refresh previews
        self.update_timer = QTimer(self)

        self.update_timer.timeout.connect(
            self.process_updates
        )

        self.update_timer.start(30)

    # --------------------------------------------------------
    # Button construction
    # --------------------------------------------------------

    def make_button(
        self,
        text,
        icon_name,
        callback=None,
        vertical=False,
    ):

        if vertical:

            button = QToolButton()

            button.setToolButtonStyle(
                Qt.ToolButtonStyle.ToolButtonTextUnderIcon
            )

        else:

            button = QPushButton()

        button.setText(text)

        button.setIcon(
            make_icon(icon_name)
        )

        button.setIconSize(
            QSize(32, 32) if vertical else QSize(24, 24)
        )

        button.setMinimumHeight(
            76 if vertical else 44
        )

        if vertical:

            button.setSizePolicy(
                QSizePolicy.Policy.Ignored,
                QSizePolicy.Policy.Fixed,
            )

            button.setMinimumWidth(0)
            button.setMaximumHeight(76)

        if callback is not None:

            button.clicked.connect(callback)

        return button

    # --------------------------------------------------------
    # User interface
    # --------------------------------------------------------

    def create_interface(self):

        layout = QVBoxLayout(self)

        layout.setSpacing(8)

        # Header
        header = QHBoxLayout()

        self.stage_label = QLabel(
            "Step 1/2 - Surface Selection"
        )

        header.addWidget(self.stage_label)
        header.addStretch()

        self.advanced_button = self.make_button(
            "Advanced Settings",
            "settings",
        )

        self.advanced_button.setCheckable(True)

        self.advanced_button.toggled.connect(
            self.toggle_advanced_settings
        )

        header.addWidget(self.advanced_button)

        layout.addLayout(header)

        # Image viewport
        self.scene = QGraphicsScene(self)

        self.image_item = self.scene.addPixmap(
            QPixmap()
        )

        self.view = CalibrationView(
            self.scene,
            self,
        )

        content = QHBoxLayout()

        content.addWidget(self.view, stretch=1)

        self.advanced_panel = (
            self.create_advanced_settings()
        )

        self.advanced_panel.hide()

        content.addWidget(self.advanced_panel)

        layout.addLayout(content, stretch=1)

        # Navigation row
        navigation = QHBoxLayout()

        navigation.addStretch()

        navigation.addWidget(
            self.make_button(
                "",
                "zoom_out",
                lambda: self.view.zoom_by(0.8),
            )
        )

        navigation.addWidget(
            self.make_button(
                "",
                "zoom_in",
                lambda: self.view.zoom_by(1.25),
            )
        )

        navigation.addWidget(
            self.make_button(
                "Fit",
                "fit",
                self.view.fit_canvas,
            )
        )

        layout.addLayout(navigation)

        # Tool selection
        self.surface_tools = QWidget()
        tools = QHBoxLayout(self.surface_tools)

        tools.setContentsMargins(0, 0, 0, 0)

        self.tool_group = QButtonGroup(self)

        self.tool_group.setExclusive(True)

        tool_definitions = [
            ("Pan", "pan", -1),
            ("Magic Wand", "wand", TOOL_MAGIC_WAND),
            ("Refine Brush", "brush", TOOL_REFINE_BRUSH),
            ("Refine Eraser", "eraser", TOOL_REFINE_ERASER),
        ]

        # QButtonGroup reserves -1, so use 100 for Pan.
        self.PAN_TOOL = 100

        for name, icon_name, tool_id in tool_definitions:

            if tool_id == -1:
                tool_id = self.PAN_TOOL

            button = self.make_button(
                name,
                icon_name,
                vertical=True,
            )

            button.setCheckable(True)

            self.tool_group.addButton(
                button,
                tool_id,
            )

            tools.addWidget(button, stretch=1)

            if tool_id == self.PAN_TOOL:

                button.setChecked(True)

        self.tool_group.idClicked.connect(
            self.select_tool
        )

        layout.addWidget(self.surface_tools)

        # Application actions
        self.surface_actions = QWidget()
        actions = QHBoxLayout(self.surface_actions)

        actions.setContentsMargins(0, 0, 0, 0)

        action_definitions = [
            ("Undo", "undo", self.undo),
            ("Reset", "reset", self.reset),
            ("Save", "save", self.save),
            ("Quit", "quit", self.close),
        ]

        for name, icon_name, callback in action_definitions:

            button = self.make_button(
                name,
                icon_name,
                callback,
                vertical=True,
            )

            actions.addWidget(
                button,
                stretch=1,
            )

        layout.addWidget(self.surface_actions)

        # Generate Boundaries
        self.generate_button = self.make_button(
            "Generate Boundaries  >>",
            "generate",
        )

        self.generate_button.setObjectName(
            "generateButton"
        )

        self.generate_button.setMinimumHeight(50)

        self.generate_button.clicked.connect(
            self.generate_boundaries
        )

        layout.addWidget(self.generate_button)

        self.boundary_controls = (
            self.create_boundary_controls()
        )

        self.boundary_controls.hide()

        layout.addWidget(self.boundary_controls)

        # Status bar
        self.status_label = QLabel(
            "Pan mode | Drag to navigate"
        )

        layout.addWidget(self.status_label)


    # --------------------------------------------------------
    # Advance Settings
    # --------------------------------------------------------

    def create_advanced_settings(self):

        panel = QScrollArea()
        panel.setWidgetResizable(True)
        panel.setFixedWidth(340)

        content = QWidget()
        layout = QVBoxLayout(content)

        # Vertically stacked image previews
        layout.addWidget(QLabel("Final mask"))

        self.mask_preview = QLabel()
        self.mask_preview.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        layout.addWidget(self.mask_preview)

        layout.addWidget(QLabel("Field overlay"))

        self.overlay_preview = QLabel()
        self.overlay_preview.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        layout.addWidget(self.overlay_preview)

        # Settings accordion
        toolbox = QToolBox()

        groups = [
            (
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
                "HSV segmentation",
                [
                    "H tolerance",
                    "S tolerance",
                    "V tolerance",
                ],
            ),
            (
                "Mask processing",
                [
                    "CCA",
                    "Closing",
                    "Kernel radius",
                ],
            ),
            (
                "Geometry visualization",
                [
                    "Show contours",
                    "Show polygons",
                    "Polygon ratio",
                ],
            ),
        ]

        self.setting_widgets = {}

        for title, names in groups:

            page = QWidget()
            page_layout = QVBoxLayout(page)

            for name in names:

                maximum = (
                    self.calibration
                    .setting_definitions[name]["maximum"]
                )

                value = self.calibration.get_setting(name)

                if maximum == 1:

                    control = QCheckBox(name)
                    control.setChecked(bool(value))

                    control.toggled.connect(
                        lambda checked, n=name:
                        self.calibration.set_setting(
                            n, int(checked)
                        )
                    )

                    page_layout.addWidget(control)

                else:

                    label = QLabel(
                        f"{name}: {value}"
                    )

                    control = QSlider(
                        Qt.Orientation.Horizontal
                    )

                    minimum = (
                        1 if name in [
                            "Refine radius",
                            "Brush spacing",
                            "Polygon ratio",
                        ] else 0
                    )

                    control.setRange(
                        minimum, maximum
                    )

                    control.setValue(
                        max(minimum, value)
                    )

                    control.setMinimumHeight(36)

                    control.valueChanged.connect(
                        lambda v, n=name, l=label:
                        self.change_setting(n, v, l)
                    )

                    page_layout.addWidget(label)
                    page_layout.addWidget(control)

                self.setting_widgets[name] = control

            page_layout.addStretch()

            toolbox.addItem(page, title)

        layout.addWidget(toolbox, stretch=1)

        panel.setWidget(content)

        return panel


    def change_setting(self, name, value, label):

        self.calibration.set_setting(name, value)

        if name == "Kernel radius":

            label.setText(
                f"Kernel size: {2 * value + 1}"
            )

        elif name == "Polygon ratio":

            label.setText(
                f"Polygon ratio: {value / 10000:.4f}"
            )

        else:

            label.setText(
                f"{name}: {value}"
            )


    def toggle_advanced_settings(self, enabled):

        self.calibration.finish_stroke()

        self.advanced_panel.setVisible(enabled)

        if enabled:
            self.refresh_advanced_previews()


    def refresh_advanced_previews(self):

        mask = cv2.cvtColor(
            self.calibration.final_mask,
            cv2.COLOR_GRAY2BGR,
        )

        previews = [
            (self.mask_preview, mask),
            (
                self.overlay_preview,
                self.calibration.overlay,
            ),
        ]

        for label, image in previews:

            pixmap = to_pixmap(image)

            pixmap = pixmap.scaled(
                290,
                165,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )

            label.setPixmap(pixmap)

    # --------------------------------------------------------
    # Create Boundary Control
    # --------------------------------------------------------

    def create_boundary_controls(self):

        panel = QWidget()
        layout = QVBoxLayout(panel)

        layout.setContentsMargins(0, 0, 0, 0)

        # Boundary selection
        boundaries = QHBoxLayout()

        self.boundary_group = QButtonGroup(self)

        self.boundary_group.setExclusive(True)

        for index in range(4):

            button = self.make_button(
                f"B{index + 1}",
                "generate",
                vertical=True,
            )

            button.setCheckable(True)

            self.boundary_group.addButton(
                button, index
            )

            boundaries.addWidget(
                button, stretch=1
            )

            if index == 0:
                button.setChecked(True)

        self.boundary_group.idClicked.connect(
            self.select_boundary
        )

        layout.addLayout(boundaries)

        # Boundary adjustment sliders
        self.boundary_sliders = {}
        self.boundary_value_labels = {}

        definitions = [
            ("translation", "Translation", -500, 500),
            ("rotation", "Rotation", -900, 900),
        ]

        for key, name, minimum, maximum in definitions:

            row = QHBoxLayout()

            label = QLabel(name)
            label.setMinimumWidth(100)

            slider = QSlider(
                Qt.Orientation.Horizontal
            )

            slider.setRange(minimum, maximum)
            slider.setValue(0)
            slider.setSingleStep(1)
            slider.setMinimumHeight(50)

            value_label = QLabel("0")
            value_label.setMinimumWidth(75)

            self.boundary_sliders[key] = slider
            self.boundary_value_labels[key] = value_label

            slider.valueChanged.connect(
                lambda value, k=key:
                self.on_boundary_adjustment(k, value)
            )

            row.addWidget(label)
            row.addWidget(slider, stretch=1)
            row.addWidget(value_label)

            layout.addLayout(row)

        # Boundary actions
        actions = QHBoxLayout()

        for name, icon_name, callback in [
            ("Back", "undo", self.back_to_surface),
            ("Reset", "reset", self.reset_boundary_adjustments),
            ("Save", "save", self.save),
            ("Quit", "quit", self.close),
        ]:

            button = self.make_button(
                name,
                icon_name,
                callback,
                vertical=True,
            )

            button.setEnabled(callback is not None)

            actions.addWidget(
                button, stretch=1
            )

        layout.addLayout(actions)

        # Geometry confirmation placeholder
        self.confirm_button = self.make_button(
            "Confirm Geometry",
            "generate",
        )

        self.confirm_button.setMinimumHeight(50)

        self.confirm_button.setObjectName(
            "generateButton"
        )

        self.confirm_button.clicked.connect(
            self.confirm_geometry
        )

        layout.addWidget(self.confirm_button)

        return panel
    
    # --------------------------------------------------------
    # Visual styling
    # --------------------------------------------------------

    def apply_style(self):

        self.setStyleSheet("""
            QWidget {
                background-color: #242424;
                color: #eeeeee;
                font-size: 13px;
            }

            QPushButton, QToolButton {
                background-color: #3d3d3d;
                border: 1px solid #555555;
                border-radius: 6px;
                padding: 8px;
            }

            QPushButton:hover, QToolButton:hover {
                background-color: #505050;
            }

            QPushButton:pressed, QToolButton:pressed {
                background-color: #285b90;
            }

            QToolButton:checked {
                background-color: #285b90;
                border: 2px solid #70a5df;
            }

            QPushButton:disabled {
                background-color: #303030;
                color: #777777;
            }

            QPushButton#generateButton {
                background-color: #237e53;
                color: white;
                font-size: 15px;
                font-weight: bold;
            }

            QPushButton#generateButton:disabled {
                background-color: #294438;
                color: #889b91;
            }

            QGraphicsView {
                border: 1px solid #555555;
            }

            QLabel {
                padding: 3px;
            }

            QSlider::groove:horizontal {
                height: 14px;
                background: #555555;
                border-radius: 7px;
            }

            QSlider::sub-page:horizontal {
                background: #397fbd;
                border-radius: 7px;
            }

            QSlider::handle:horizontal {
                background: #eeeeee;
                border: 2px solid #397fbd;
                width: 30px;
                margin: -9px 0;
                border-radius: 16px;
            }

            QSlider::handle:horizontal:hover {
                background: #ffffff;
                border-color: #70a5df;
            }

            QSlider::handle:horizontal:pressed {
                background: #70a5df;
            }
        """)

    # --------------------------------------------------------
    # Tool selection
    # --------------------------------------------------------

    def select_tool(self, tool_id):

        self.calibration.finish_stroke()

        if tool_id == self.PAN_TOOL:

            self.view.set_pan_mode(True)

            self.status_label.setText(
                "Pan mode | Drag to navigate"
            )

        else:

            self.calibration.selected_tool = tool_id

            self.view.set_pan_mode(False)

            names = {
                TOOL_MAGIC_WAND: "Magic Wand",
                TOOL_REFINE_BRUSH: "Refine Brush",
                TOOL_REFINE_ERASER: "Refine Eraser",
            }

            self.status_label.setText(
                f"{names[tool_id]} | Draw on the image"
            )

        self.calibration.preview_dirty = True

    # --------------------------------------------------------
    # Application actions
    # --------------------------------------------------------

    def undo(self):

        self.calibration.undo_sample()

    def reset(self):

        self.calibration.reset_samples()

    def save(self):

        self.calibration.save_calibration()

    # --------------------------------------------------------
    # Processing and visualization
    # --------------------------------------------------------

    def generate_boundaries(self):

        calibration = self.calibration

        calibration.finish_stroke()

        self.process_updates()

        if cv2.countNonZero(calibration.final_mask) > 0:

            calibration.generate_boundaries()

        else:

            calibration.boundary_geometry = None

        # Automatic geometry failed.
        if calibration.boundary_geometry is None:

            answer = QMessageBox.question(
                self,
                "Manual Boundary Initialization",
                "Automatic boundary detection could not "
                "initialize a valid playing area.\n\n"
                "Initialize four provisional manual "
                "boundaries instead?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )

            if answer != QMessageBox.StandardButton.Yes:

                self.status_label.setText(
                    "Refine the surface and try again"
                )

                self.process_updates()
                return

            geometry = initialize_manual_geometry(
                calibration.final_mask
            )

            if geometry is None:

                self.status_label.setText(
                    "Manual initialization failed"
                )

                return

            calibration.boundary_geometry = geometry

            calibration.boundary_mask = (
                calibration.final_mask.copy()
            )

            calibration.boundaries_stale = False

            calibration.calibration_stage = "boundary"

            calibration.selected_boundary = 0

            print(
                "Manual boundary fallback initialized",
                flush=True,
            )

        # Preserve the initial geometry.
        self.original_boundary_geometry = (
            calibration.boundary_geometry
        )

        calibration.boundary_geometry = (
            initialize_editable_geometry(
                self.original_boundary_geometry
            )
        )

        # Close Advanced Settings.
        self.advanced_button.setChecked(False)
        self.advanced_panel.hide()
        self.advanced_button.hide()

        # Hide Surface Selection controls.
        self.surface_tools.hide()
        self.surface_actions.hide()
        self.generate_button.hide()

        # Show Boundary Adjustment controls.
        self.boundary_controls.show()

        self.boundary_group.button(0).setChecked(True)

        self.sync_boundary_sliders()

        self.stage_label.setText(
            "Step 2/2 - Boundary Adjustment"
        )

        self.view.set_pan_mode(True)

        manual = calibration.boundary_geometry.get(
            "manual_fallback", False
        )

        if manual:

            self.status_label.setText(
                "Manual geometry | Unconfirmed | B1 selected"
            )

        else:

            self.status_label.setText(
                "Automatic geometry | Unconfirmed | B1 selected"
            )

        calibration.preview_dirty = True

        self.process_updates()

        QTimer.singleShot(
            0, self.view.fit_canvas
        )

    def confirm_geometry(self):
        """Confirm and export the final playing area."""

        if not self.calibration.confirm_geometry():

            self.status_label.setText(
                "Geometry confirmation failed"
            )

            return

        self.calibration.save_calibration()

        self.confirm_button.setText(
            "Geometry Confirmed"
        )

        self.status_label.setText(
            "Geometry confirmed and saved"
        )

        self.process_updates()

    def sync_boundary_sliders(self):
        """Display parameters of the selected boundary."""

        geometry = self.calibration.boundary_geometry

        if geometry is None:
            return

        index = self.calibration.selected_boundary

        boundary = geometry["boundaries"][index]

        translation = boundary["translation_px"]
        rotation = boundary["rotation_deg"]

        values = {
            "translation": round(translation),
            "rotation": round(rotation * 10),
        }

        # Prevent slider synchronization from triggering
        # additional geometry adjustments.
        for key, value in values.items():

            slider = self.boundary_sliders[key]

            previous = slider.blockSignals(True)

            slider.setValue(value)

            slider.blockSignals(previous)

        self.boundary_value_labels[
            "translation"
        ].setText(f"{translation:.0f} px")

        self.boundary_value_labels[
            "rotation"
        ].setText(f"{rotation:.1f}°")


    def on_boundary_adjustment(self, parameter, value):
        """Apply an absolute adjustment to the selected line."""

        calibration = self.calibration

        if calibration.calibration_stage != "boundary":
            return

        geometry = calibration.boundary_geometry

        if geometry is None:
            return

        index = calibration.selected_boundary

        parameters = {}

        if parameter == "translation":

            parameters["translation_px"] = float(value)

        elif parameter == "rotation":

            parameters["rotation_deg"] = value / 10.0

        updated = adjust_boundary(
            geometry,
            index=index,
            **parameters,
        )

        # Reject invalid geometry and restore slider values.
        if updated is None:

            self.sync_boundary_sliders()

            self.status_label.setText(
                "Invalid adjustment | "
                "Previous valid geometry retained"
            )

            return

        # Accept the updated geometry.
        calibration.boundary_geometry = updated

        self.confirm_button.setText(
            "Confirm Geometry"
        )

        calibration.preview_dirty = True

        self.sync_boundary_sliders()

        virtual_count = sum(
            not (
                0 <= x < calibration.width
                and 0 <= y < calibration.height
            )
            for x, y in updated["corners"]
        )

        self.status_label.setText(
            f"B{index + 1} selected | "
            f"Virtual corners: {virtual_count}/4 | "
            f"Geometry unconfirmed"
        )

        self.process_updates()


    def reset_boundary_adjustments(self):
        """Restore all four original automatic boundaries."""

        if self.calibration.calibration_stage != "boundary":
            return

        self.calibration.boundary_geometry = (
            initialize_editable_geometry(
                self.original_boundary_geometry
            )
        )

        self.calibration.preview_dirty = True

        self.sync_boundary_sliders()

        self.status_label.setText(
            "Original automatic geometry restored"
        )

        self.process_updates()

    def select_boundary(self, index):

        self.calibration.select_boundary(index)

        self.sync_boundary_sliders()

        self.status_label.setText(
            f"Geometry unconfirmed | "
            f"B{index + 1} selected"
        )

        self.process_updates()


    def back_to_surface(self):

        self.calibration.back_to_surface()

        if self.calibration.boundary_geometry is not None:

            self.calibration.boundary_geometry[
                "confirmed"
            ] = False

        self.confirm_button.setText(
            "Confirm Geometry"
        )

        self.boundary_controls.hide()

        self.surface_tools.show()
        self.surface_actions.show()
        self.generate_button.show()
        self.advanced_button.show()

        self.stage_label.setText(
            "Step 1/2 - Surface Selection"
        )

        # Return to safe navigation mode
        self.tool_group.button(
            self.PAN_TOOL
        ).setChecked(True)

        self.select_tool(self.PAN_TOOL)

        self.process_updates()

        QTimer.singleShot(
            0, self.view.fit_canvas
        )

    def process_updates(self):

        calibration = self.calibration

        # Segmentation runs after stroke completion.
        if calibration.dirty and not calibration.drawing:

            calibration.update_segmentation()
            calibration.update_contours()

            calibration.dirty = False
            calibration.geometry_dirty = True
            calibration.preview_dirty = True

        # Polygon approximation.
        if (
            calibration.geometry_dirty
            and not calibration.drawing
        ):

            calibration.update_polygons()

            calibration.geometry_dirty = False
            calibration.preview_dirty = True

        # Visualization update.
        if calibration.preview_dirty:

            self.refresh_canvas()

            calibration.preview_dirty = False

    def clear_geometry_items(self):
        """Remove previously rendered geometry objects."""

        for item in self.geometry_items:
            self.scene.removeItem(item)

        self.geometry_items.clear()


    def add_geometry_label(self, text, x, y, colour):

        font = QFont()
        font.setPointSize(10)
        font.setBold(True)

        item = self.scene.addSimpleText(
            text,
            font,
        )

        item.setBrush(
            QBrush(QColor(colour))
        )

        item.setFlag(
            QGraphicsItem.GraphicsItemFlag
            .ItemIgnoresTransformations,
            True,
        )

        item.setPos(x, y)
        item.setZValue(30)

        self.geometry_items.append(item)


    def render_native_geometry(self):
        """Render field geometry in original image coordinates."""

        calibration = self.calibration
        geometry = calibration.boundary_geometry

        if geometry is None:
            return

        self.clear_geometry_items()

        entering_boundary_stage = (
            not self.native_geometry_active
        )

        # Preserve the current viewport centre.
        view_center = self.view.mapToScene(
            self.view.viewport().rect().center()
        )

        # Display the original camera image without rescaling.
        if entering_boundary_stage:

            self.image_item.setPixmap(
                to_pixmap(calibration.frame)
            )

            self.native_geometry_active = True

        corners = geometry["corners"]

        # ----------------------------------------------------
        # Camera frame outline
        # ----------------------------------------------------

        frame_pen = QPen(QColor("#aaaaaa"))
        frame_pen.setWidth(1)
        frame_pen.setCosmetic(True)

        frame_outline = self.scene.addRect(
            QRectF(
                0,
                0,
                calibration.width,
                calibration.height,
            ),
            frame_pen,
        )

        frame_outline.setZValue(5)

        self.geometry_items.append(frame_outline)

        # ----------------------------------------------------
        # Boundary lines
        # ----------------------------------------------------

        for index in range(4):

            x1, y1 = corners[(index - 1) % 4]
            x2, y2 = corners[index]

            selected = (
                index == calibration.selected_boundary
            )

            colour = (
                "#ffda54"
                if selected
                else "#55d5f7"
            )

            pen = QPen(QColor(colour))

            pen.setWidth(
                4 if selected else 2
            )

            # Keep line width constant while zooming.
            pen.setCosmetic(True)

            item = self.scene.addLine(
                x1, y1,
                x2, y2,
                pen,
            )

            item.setZValue(
                15 if selected else 10
            )

            self.geometry_items.append(item)

            midpoint_x = (x1 + x2) / 2
            midpoint_y = (y1 + y2) / 2

            self.add_geometry_label(
                f"B{index + 1}",
                midpoint_x,
                midpoint_y,
                colour,
            )

        # ----------------------------------------------------
        # Visible and virtual corners
        # ----------------------------------------------------

        for index, (x, y) in enumerate(corners):

            virtual = not (
                0 <= x < calibration.width
                and 0 <= y < calibration.height
            )

            colour = (
                "#ff9b38"
                if virtual
                else "#ffda54"
            )

            marker = self.scene.addEllipse(
                -5, -5, 10, 10,
                QPen(QColor("#ffffff")),
                QBrush(QColor(colour)),
            )

            marker.setFlag(
                QGraphicsItem.GraphicsItemFlag
                .ItemIgnoresTransformations,
                True,
            )

            marker.setPos(x, y)
            marker.setZValue(20)

            self.geometry_items.append(marker)

            label = f"C{index + 1}"

            if virtual:
                label += " (V)"

            self.add_geometry_label(
                label,
                x,
                y,
                colour,
            )

        # ----------------------------------------------------
        # Scene bounds including virtual corners
        # ----------------------------------------------------

        min_x = min(
            0.0,
            min(p[0] for p in corners),
        )

        min_y = min(
            0.0,
            min(p[1] for p in corners),
        )

        max_x = max(
            float(calibration.width),
            max(p[0] for p in corners),
        )

        max_y = max(
            float(calibration.height),
            max(p[1] for p in corners),
        )

        margin = 100

        fit_rect = QRectF(
            min_x - margin,
            min_y - margin,
            max_x - min_x + 2 * margin,
            max_y - min_y + 2 * margin,
        )

        self.geometry_fit_rect = fit_rect

        # Expand the navigable scene without shrinking it
        # after each boundary adjustment.
        if entering_boundary_stage:

            self.scene.setSceneRect(fit_rect)

        else:

            expanded = self.scene.sceneRect().united(
                fit_rect
            )

            if expanded != self.scene.sceneRect():

                self.scene.setSceneRect(expanded)

                self.view.centerOn(view_center)

    def refresh_canvas(self):

        calibration = self.calibration

        # Stage 2: Native Qt geometry rendering.
        if (
            calibration.calibration_stage == "boundary"
            and calibration.boundary_geometry is not None
        ):

            self.render_native_geometry()

            return

        # Stage 1: Full-resolution surface rendering.
        if self.native_geometry_active:

            self.clear_geometry_items()

            self.native_geometry_active = False

            self.geometry_fit_rect = None

        image = calibration.render_canvas(
            full_resolution=True
        )

        pixmap = to_pixmap(image)

        self.image_item.setPixmap(pixmap)

        rect = self.image_item.boundingRect()

        if rect != self.scene.sceneRect():

            self.scene.setSceneRect(rect)

        if self.advanced_panel.isVisible():

            self.refresh_advanced_previews()

    def closeEvent(self, event):

        self.update_timer.stop()

        self.calibration.finish_stroke()

        super().closeEvent(event)


# ============================================================
# Entry point
# ============================================================

def main():

    args = parse_args()

    app = QApplication(sys.argv[:1])

    calibration = FieldCalibration(
        image_path=args.image,
        output_dir=args.output,
    )

    window = CalibrationWindow(calibration)

    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()