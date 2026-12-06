# M4 Field detection and calibration

**Status** · Completed for stationary-camera footage on the development laptop

M4 turns a reference frame into a user-confirmed playing area. The detection pipeline can use that area to reject YOLO person detections whose estimated ground contact falls outside the field. [M2 and M3 acquisition and detection](02_03_acquisition_detection.md)

## Offline calibration

```mermaid
flowchart TD
    Image["Reference image"] --> Wand["Magic Wand · interactive HSV sampling"]
    Image --> HSV["HSV thresholding"]
    Wand --> HSV
    HSV --> Close["Morphological closing"]
    Close --> CCA["Seeded connected components"]
    Wand -->|Sample locations| CCA
    CCA --> Refine["Apply local additions and removals"]
    Image --> Tools["Local HSV Refine Brush and Eraser"]
    Tools --> Refine
    Refine --> Surface["Corrected surface mask · final_mask.png"]
    Surface --> DisplayContours["External contours for inspection"]
    DisplayContours --> DP["Douglas–Peucker polygons"]
    Surface --> Dense["Dense external contour points"]
    Dense --> Ransac["Refined RANSAC line candidates"]
    Ransac --> NMS["Geometric non-maximum suppression"]
    NMS --> Quad["Try four-boundary quadrilateral reconstruction"]
    Quad -->|Valid| Corners["Adjacent intersections including virtual corners"]
    Quad -->|Initialization fails| Manual["User opts into provisional manual boundaries"]
    Surface -->|Bounding rectangle if available| Manual
    Manual --> Adjust["Adjust individual boundaries and recalculate corners"]
    Corners --> Adjust
    Adjust --> Confirm["Validate and explicitly confirm geometry"]
    Confirm --> Mask["Clip and rasterize authoritative field_mask.png"]
    Confirm --> JSON["Export calibration.json · schema v7"]
    Mask -->|Filename and coverage| JSON
    DP -->|Surface diagnostics| JSON
    NMS -->|Proposal diagnostics| JSON
```

Closing and connected component selection are enabled by default and can be toggled. The PySide6 editor also offers manual initialization when the surface mask is empty.

### Surface segmentation and refinement

| Stage | Method and engineering decision | Implementation |
|---|---|---|
| Adaptive HSV thresholding | HSV lets the editor set separate hue, saturation and brightness tolerances. The Magic Wand takes the median HSV colour of a 7 × 7 neighbourhood per sample. Per-channel sample minima and maxima, padded by default tolerances of (5, 10, 15) and clipped to OpenCV's HSV ranges, define the bounds for `cv2.inRange()`. Additional samples extend the range to cover local colour and lighting variation. | `sample_colour()`, `calculate_thresholds()`, `segment_field()` |
| Morphological closing | Dilation followed by erosion fills small holes and bridges nearby foreground regions before component selection, so one seed can retain more of a fragmented surface. The default 31 × 31 rectangular kernel balances reconnecting turf against bridging gaps that should remain open. | `apply_closing()`, `segment_field()` |
| Seeded connected component analysis (CCA) | Label 8-connected foreground regions and retain the dominant foreground label in each sample's radius-three neighbourhood. Multiple seeds can retain multiple regions and remove disconnected regions with similar colours. Earlier largest-component selection could discard a desired fragment or keep the wrong region. | `keep_seeded_components()` |
| Local refinement | The Refine Brush adds pixels and the Refine Eraser removes them. Each samples HSV at stroke points, applies local thresholds inside a circular area (default radius 50 px), and keeps connected matches near each point. Replaying stroke history gives later strokes precedence where they overlap. The corrected mask is the automatic mask plus additions with removals applied. Local edits avoid widening the global range for the whole frame. | `create_local_selection()`, `FieldCalibration.finish_stroke()`, `FieldCalibration.apply_local_refinements()` |

These functions live in [field_calibration.py](../../src/field_calibration.py). Colour provides a surface cue even when markings are faint. The same turf can extend into overlapping playing areas or beyond the active boundaries of a game played on the middle third of a larger pitch. The operator defines that extent during geometry confirmation.

| Raw HSV selection | Closing and seeded CCA | Corrected surface |
|---|---|---|
| ![Raw HSV mask with holes and background matches](../assets/m4_hsv_mask.png) | ![Automatic surface mask after closing and seeded selection](../assets/m4_automatic_surface_mask.png) | ![Corrected surface mask after local edits](../assets/m4_refined_surface_mask.png) |
| `segment_field()` exposes gaps and isolated colour matches. | `apply_closing()` and `keep_seeded_components()` reconnect turf and retain seeded regions. | `apply_local_refinements()` applies local edits, visible along the right edge in this example. |

### Contours and boundary proposals

`extract_contours()` traces external outlines of the corrected mask with `CHAIN_APPROX_SIMPLE`. The outlines expose spatial structure such as straight runs and occlusion cutouts. `approximate_polygons()` applies Douglas–Peucker with `cv2.approxPolyDP()`, using a default epsilon of 0.005 × contour perimeter, to make the outlines easier to inspect. In a separate branch, `extract_dense_contour_points()` traces the corrected mask with `CHAIN_APPROX_NONE` and excludes points near image edges. These dense points feed RANSAC. [field_geometry.py](../../src/field_geometry.py)

| External contours | Douglas–Peucker polygons |
|---|---|
| ![External contours tracing the corrected surface](../assets/m4_surface_contours.png) | ![Simplified surface polygons with explicit vertices](../assets/m4_surface_polygons.png) |
| `extract_contours()` exposes occlusion cutouts and irregular edges. | `approximate_polygons()` reduces outlines to fewer vertices. Both overlays use `draw_surface_geometry()`. |

**Refined RANSAC.** `fit_ransac_line()` samples pairs of points to propose lines. `evaluate_line_support()` selects points within the perpendicular distance threshold, projects them along the line and splits support at large gaps. Each run must meet minimum count, length, point density and projected bin coverage. The score is inlier count × coverage. The strongest model is refined with least-squares `cv2.fitLine()` and rechecked for support, with the original fit retained if refinement fails validation. `extract_boundary_candidates()` removes the winning support and repeats. This allows straight segments to emerge from noisy, curved or incomplete outlines.

**Geometric NMS.** Separate fits can describe the same physical edge. `suppress_boundary_candidates()` sorts by support score and uses `compare_lines()` to compare each candidate with stronger survivors. A weaker candidate is suppressed when it satisfies all four similarity tests below. Overlap is measured along the stronger line as a fraction of the shorter projected segment. Distance is measured from the weaker segment's midpoint to the stronger line. After suppression the list is capped at four. The final `propose_boundaries()` pipeline goes directly from refined RANSAC to NMS. Explicit line merging was investigated and proved unnecessary for these proposals. [field_geometry.py](../../src/field_geometry.py)

| Stage | Current defaults |
|---|---|
| RANSAC sampling | 500 trials per fit, random seed 42, 5 px image-border exclusion, up to 8 raw candidates |
| RANSAC support | Distance ≤ 5 px, ≥ 60 inliers, projected length ≥ 100 px, density ≥ 0.30 points/px, split at gaps > 80 px, ≥ 50% occupancy in 20 px bins |
| Geometric NMS | Angle difference ≤ 10°, perpendicular distance ≤ 35 px, projected overlap ≥ 50%, weaker-to-stronger score ratio ≤ 0.60, up to 4 retained proposals |

### Reconstruction, adjustment and confirmation

- **Reconstruct.** A rectangular pitch generally projects to a quadrilateral, with image-space sides that can converge and corners that can have non-right angles. `initialize_boundaries()` needs four proposals and represents them as normalized implicit lines `ax + by + c = 0` with unit-length normals. It tests unique cyclic orderings, intersects adjacent lines, checks finite coordinates, nondegenerate edges, strict convexity and area, and chooses the valid ordering with the greatest mean segment overlap with its reconstructed sides. Infinite lines let it recover virtual corners beyond the camera image. [field_geometry.py](../../src/field_geometry.py)
- **Initialize and adjust.** If the automatic quadrilateral fails, the PySide6 editor offers `initialize_manual_geometry()`, which starts from the corrected surface's bounding rectangle or a camera rectangle (inset when no surface is selected, full frame for degenerate bounds). This is provisional geometry for the operator to align. The editor offers one set of translation and rotation controls per selected boundary and an extended view. `adjust_boundary()` rotates the original line around its pivot, translates perpendicular to the rotated line and calls `recalculate_boundary_geometry()` to update intersections. Invalid changes leave the previous valid geometry in place. [field_geometry.py](../../src/field_geometry.py) · [field_calibration_ui.py](../../src/field_calibration_ui.py)
- **Confirm and export.** `FieldCalibration.confirm_geometry()` checks that geometry is current and valid and yields a non-empty visible mask. `create_field_mask()` clips the quadrilateral against the frame with `cv2.intersectConvexConvex()` and fills the clipped polygon with `cv2.fillConvexPoly()`. The model keeps its original virtual corner coordinates. `save_calibration()` exports `final_mask.png` as corrected colour-based surface segmentation and `field_mask.png` as the authoritative confirmed playing area. The latter follows the operator-confirmed boundaries even where turf colour continues past them. [field_geometry.py](../../src/field_geometry.py) · [field_calibration.py](../../src/field_calibration.py)

| Extended quadrilateral | Confirmed playing area |
|---|---|
| ![Four sides with virtual corners C2 and C3 outside the camera frame](../assets/m4_virtual_corners.png) | ![Confirmed playing area in green within the camera frame](../assets/m4_confirmed_field_overlay.png) |
| `draw_extended_geometry()` shows both virtual corners. The exported preview footer prints “Geometry unconfirmed” even for the confirmed session. | `create_overlay()` displays the visible area from `create_field_mask()` in green. |

## Runtime detection

```mermaid
flowchart TD
    CLI{"--calibration supplied?"}
    CLI -->|Yes, at initialization| Init["Load and validate calibration JSON and field mask once"]
    Init --> Mask["In-memory binary field mask"]
    Source["Frame acquisition"] --> Schedule{"Optional real-time scheduler"}
    Schedule -->|Disabled or frame due| YOLO["YOLO person detection"]
    Schedule -->|Skip| Drop["Frame skipped before inference"]
    YOLO --> Filter{"Field filtering enabled?"}
    CLI -.-> Filter
    Filter -->|No| Accept["Accepted detections"]
    Filter -->|Yes| Foot["Estimate ground contact from box bottom centre"]
    Foot --> Lookup{"Ground point inside field mask?"}
    Mask --> Lookup
    Lookup -->|Yes| Accept
    Lookup -->|No| Reject["Rejected detections · counted and removed"]
    Accept --> Show["Optional annotated visualization"]
    Accept --> Record["Optional annotated video recording · non-real-time"]
    Accept -.-> Tracking["M5 multi-object tracking · future"]
```

`FieldFilter.__init__()` loads schema v7 JSON and the referenced grayscale mask once. It requires confirmed, current geometry and a confirmed playing area. It checks that the mask is readable, matches the calibration dimensions, contains only 0 and 255, and has some foreground. `main()` checks source dimensions at startup and `validate_frame()` checks processed frames. [field_filter.py](../../src/field_filter.py) · [main.py](../../src/main.py)

For a YOLO box `(x1, y1, x2, y2)`, `ground_contact_point()` estimates:

```text
x_foot = (x1 + x2) / 2
y_foot = y2
```

The bottom centre approximates where the person meets the pitch. The box centre is higher on the body, and overlap can include pixels from the body that project onto the pitch even when the person's feet are outside. `accepts_box()` handles a bottom edge clipped to exactly the image height by using the last row. `contains_point()` floors coordinates, checks bounds and tests one pixel for 255 in O(1) per detection. Filtering runs after YOLO inference, so it reduces downstream detections while leaving inference on processed frames intact. A retained detection is a person estimated to be inside the field and may be a non-player.

## Calibration export · schema v7

The inspected confirmed export is 1920 × 1080 with 28.73% visible playing-area coverage. `FieldCalibration.save_calibration()` writes the JSON and images together.

| JSON keys | Contents |
|---|---|
| `schema_version`, `reference_image`, `image_width`, `image_height` | Schema version 7, source reference image path and original pixel dimensions. |
| `samples`, `strokes`, `lower_hsv`, `upper_hsv`, `settings` | Sample positions and HSV values, Magic Wand stroke spans, thresholds and segmentation settings. |
| `local_refinement`, `surface_geometry` | Refinement defaults, action metadata and changed pixel counts. Per-action raster masks are omitted from JSON. Surface diagnostics include inspection contours, simplified polygons, settings and timings. |
| `boundary_geometry.confirmed`, `boundary_geometry.outdated`, `boundary_geometry.proposal_result` | Confirmation and staleness flags, plus raw, retained and suppressed candidates, fitting parameters and timings. |
| `boundary_geometry.initialized_geometry` | Current editable geometry, including adjustments. Each boundary stores current and original line coefficients, pivot, translation and rotation. `corners` stores all four intersections in image coordinates, including off-frame values. |
| `playing_area.confirmed`, `playing_area.source`, `playing_area.mask_file`, `playing_area.coverage_percent` | Confirmation, source marker `confirmed_geometry`, mask filename relative to the JSON directory, and percent of visible pixels inside the mask. |

Runtime reads the schema version, image dimensions, geometry confirmation and outdated flags, and playing-area confirmation, source and mask filename. It computes coverage from the loaded mask. The remaining fields support calibration and diagnostics. Restoring a saved interactive editor session is deferred.

## Measured results

**Offline boundaries.** A standalone experiment reduced 7 raw candidates to 4 retained proposals. Fitting took 225.73 ms and NMS took 0.26 ms, for 225.99 ms combined in that run. Calibration is a one-time cost for a stationary camera and playing-area setup, outside the per-frame pipeline. The inspected schema v7 export has 8 raw candidates and 4 retained.

**Standalone filter.** At 1920 × 1080 with 30 simulated detections per frame over 10,000 frames (300,000 boxes), mean filtering latency was 0.0397 ms per frame, or 0.119% of a 30 FPS frame budget.

| Integrated metric | Without filtering | With filtering |
|---|---:|---:|
| Processed frames | 300 | 300 |
| Raw detections | 3,698 | 3,698 |
| Accepted detections | 3,698 | 2,975 |
| Rejected detections | 0 | 723 |
| Rejection ratio | 0% | 19.55% |
| Average filtering latency | N/A | 0.30 ms |
| Pipeline FPS | 61.38 | 60.98 |

The identical raw counts reflect filtering downstream of YOLO. Throughput fell by about 0.65% in this comparison.

**Real-time integration.** With visualization and a 30 FPS target, throughput reached 23.03 FPS over 600 processed frames with 177 skipped. The rejection ratio was 19.61%. Filtering averaged 0.44 ms with a P95 of 0.68 ms. YOLO inference and OpenCV GUI handling were the main measured bottlenecks. Rejection ratio measures the share of detections removed. Classification accuracy would require labelled ground truth.

## Source organization

| Module | Responsibility |
|---|---|
| [field_calibration.py](../../src/field_calibration.py) | Calibration state, HSV segmentation, local edits, confirmation and export |
| [field_geometry.py](../../src/field_geometry.py) | Contours, polygon simplification, line proposals and suppression, quadrilateral editing and mask rasterization |
| [field_calibration_ui.py](../../src/field_calibration_ui.py) | PySide6 surface selection, boundary adjustment, geometry preview and confirmation |
| [field_filter.py](../../src/field_filter.py) | Runtime calibration loading, validation and ground-point mask lookup |
| [main.py](../../src/main.py) | Acquisition, optional scheduling, detection, optional filtering, profiling and output |

## Usage

Run from the repository root in an environment with PySide6. The laptop lockfile pins PySide6 6.12.1, but the Docker build's `requirements.txt` does not install it. Install it separately in the environment running the editor. The current Dockerfile lists Qt EGL/X11 support libraries `libegl1`, `libsm6`, `libice6`, `libxcb-cursor0`, `libxkbcommon-x11-0`, `libxcb-icccm4`, `libxcb-keysyms1` and `libxcb-xkb1`. The PySide6 editor has no verified Docker launch in this documentation. [Laptop dependency lockfile](../../requirements.laptop.lock.txt) · [Install requirements](../../requirements.txt) · [Dockerfile](../../Dockerfile)

```bash
python -m src.field_calibration_ui \
    --output outputs/field_calibration_temp
```

The editor defaults to `outputs/field_inspection/outdoor_original.png` and writes to `outputs/field_calibration` unless `--output` is set. Use `--image` to point to a reference frame from the same camera view and resolution as the video. Select the surface with the Magic Wand, refine if needed, generate boundaries, adjust them, and confirm the geometry to export it.

```bash
python -m src.main \
    --source data/videos/test_video.mp4 \
    --calibration outputs/field_calibration_temp/calibration.json \
    --show
```

```bash
python -m src.main \
    --source data/videos/test_video.mp4 \
    --calibration outputs/field_calibration_temp/calibration.json \
    --realtime \
    --fps 30 \
    --show \
    --profile
```

Omit `--calibration` to disable filtering. The source defaults to the example video and the real-time target defaults to 30 FPS. Display, profiling, real-time scheduling and recording are opt-in. Use `--save-video` in non-real-time mode, with `--output` to override `outputs/detection_test.mp4`.

## Limitations and deferred work

- Validation primarily used one outdoor viewpoint. Calibration assumes a stationary camera and matching reference and video resolutions.
- Box bottom centre is an approximation of ground contact. Quantitative filtering accuracy against ground truth is pending.
- The measured visualized run fell short of sustained 30 FPS.
- Direct multitouch boundary manipulation, magnetic snapping, PySide6 window position and size persistence, interactive session restoration and legacy OpenCV calibration UI cleanup are deferred.
