"""Football field geometry algorithms."""

import cv2
import numpy as np
from copy import deepcopy

DEFAULT_POLYGON_RATIO = 0.005


def extract_contours(mask):
    """Extract external contours from a binary surface mask."""

    if mask is None:
        return []

    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    return list(contours)


def approximate_polygons(
    contours,
    ratio=DEFAULT_POLYGON_RATIO,
):
    """Simplify external contours into polygons."""

    if ratio <= 0:
        raise ValueError(
            "Polygon approximation ratio must be positive."
        )

    polygons = []

    for contour in contours:

        perimeter = cv2.arcLength(
            contour,
            True,
        )

        epsilon = ratio * perimeter

        polygon = cv2.approxPolyDP(
            contour,
            epsilon,
            True,
        )

        polygons.append(polygon)

    return polygons




# ============================================================
# Boundary estimation configuration
# ============================================================

DEFAULT_RANSAC_PARAMETERS = {
    "iterations": 500,
    "distance_threshold": 5.0,
    "min_inliers": 60,
    "min_length": 100.0,
    "border_margin": 5,
    "min_density": 0.30,
    "max_gap": 80.0,
    "min_coverage": 0.50,
    "bin_size": 20.0,
    "max_candidates": 8,
    "random_seed": 42,
}

DEFAULT_NMS_PARAMETERS = {
    "max_angle": 10.0,
    "max_distance": 35.0,
    "min_overlap": 0.50,
    "max_score_ratio": 0.60,
    "max_candidates": 4,
}


# ============================================================
# Dense contour extraction
# ============================================================

def extract_dense_contour_points(mask, border_margin=5):
    """Extract contour points eligible for boundary fitting."""

    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        return np.empty((0, 2), dtype=np.float64)

    points = np.concatenate([
        contour.reshape(-1, 2)
        for contour in contours
    ]).astype(np.float64)

    height, width = mask.shape[:2]

    eligible = (
        (points[:, 0] >= border_margin)
        & (points[:, 0] < width - border_margin)
        & (points[:, 1] >= border_margin)
        & (points[:, 1] < height - border_margin)
    )

    return points[eligible]


# ============================================================
# Geometric support evaluation
# ============================================================

def evaluate_line_support(
    points,
    origin,
    direction,
    parameters,
):
    """Evaluate contiguous, sufficiently dense line support."""

    origin = np.asarray(origin, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)

    norm = np.linalg.norm(direction)

    if norm < 1e-12:
        return None

    direction = direction / norm

    normal = np.array([
        -direction[1],
        direction[0],
    ])

    offsets = points - origin

    distances = np.abs(offsets @ normal)

    indices = np.flatnonzero(
        distances <= parameters["distance_threshold"]
    )

    if len(indices) < parameters["min_inliers"]:
        return None

    projections = offsets[indices] @ direction

    order = np.argsort(projections)

    indices = indices[order]
    projections = projections[order]

    # Split support at large longitudinal gaps.
    split_positions = np.flatnonzero(
        np.diff(projections) > parameters["max_gap"]
    ) + 1

    index_groups = np.split(indices, split_positions)
    projection_groups = np.split(
        projections,
        split_positions,
    )

    best = None

    for group, projected in zip(
        index_groups,
        projection_groups,
    ):

        count = len(group)

        if count < parameters["min_inliers"]:
            continue

        length = float(projected[-1] - projected[0])

        if length < parameters["min_length"]:
            continue

        density = count / length

        if density < parameters["min_density"]:
            continue

        relative = projected - projected[0]

        bins = np.floor(
            relative / parameters["bin_size"]
        ).astype(int)

        total_bins = int(
            np.floor(length / parameters["bin_size"])
        ) + 1

        coverage = len(np.unique(bins)) / total_bins

        if coverage < parameters["min_coverage"]:
            continue

        score = count * coverage

        if best is not None and score <= best["score"]:
            continue

        inliers = np.zeros(len(points), dtype=bool)
        inliers[group] = True

        start = origin + projected[0] * direction
        end = origin + projected[-1] * direction

        angle = float(
            np.degrees(
                np.arctan2(direction[1], direction[0])
            ) % 180.0
        )

        best = {
            "start": start.tolist(),
            "end": end.tolist(),
            "origin": origin.tolist(),
            "direction": direction.tolist(),
            "inlier_count": int(count),
            "length_px": length,
            "angle_deg": angle,
            "density": float(density),
            "coverage": float(coverage),
            "max_gap_px": float(
                np.max(np.diff(projected))
            ),
            "mean_error_px": float(
                np.mean(distances[group])
            ),
            "score": float(score),
            "inliers": inliers,
        }

    return best


# ============================================================
# Refined RANSAC line fitting
# ============================================================

def fit_ransac_line(points, rng, parameters):
    """Estimate and refine the strongest supported line."""

    if len(points) < parameters["min_inliers"]:
        return None

    best = None

    for _ in range(parameters["iterations"]):

        indices = rng.choice(
            len(points),
            size=2,
            replace=False,
        )

        p1, p2 = points[indices]

        direction = p2 - p1

        if np.linalg.norm(direction) < 1e-12:
            continue

        result = evaluate_line_support(
            points,
            p1,
            direction,
            parameters,
        )

        if result is None:
            continue

        if best is None or result["score"] > best["score"]:
            best = result

    if best is None:
        return None

    # Refine the winning model using its supporting points.
    support = points[best["inliers"]].astype(np.float32)

    vx, vy, x0, y0 = cv2.fitLine(
        support,
        cv2.DIST_L2,
        0,
        0.01,
        0.01,
    ).reshape(-1)

    refined = evaluate_line_support(
        points,
        np.array([x0, y0]),
        np.array([vx, vy]),
        parameters,
    )

    if refined is not None:
        return refined

    return best


# ============================================================
# Iterative candidate extraction
# ============================================================

def extract_boundary_candidates(mask, parameters=None):
    """Extract multiple boundary candidates from a surface mask."""

    config = {
        **DEFAULT_RANSAC_PARAMETERS,
        **(parameters or {}),
    }

    remaining = extract_dense_contour_points(
        mask,
        config["border_margin"],
    )

    rng = np.random.default_rng(
        config["random_seed"]
    )

    candidates = []

    for candidate_id in range(
        1,
        config["max_candidates"] + 1,
    ):

        result = fit_ransac_line(
            remaining,
            rng,
            config,
        )

        if result is None:
            break

        inliers = result.pop("inliers")

        result["id"] = candidate_id
        result["source_ids"] = [candidate_id]

        candidates.append(result)

        # Remove accepted support before fitting the next line.
        remaining = remaining[~inliers]

    return candidates



# ============================================================
# Geometry-based Non-Maximum Suppression
# ============================================================

def compare_lines(strong, weak, parameters):
    """Compare two line candidates for geometric redundancy."""

    angle = abs(
        strong["angle_deg"] - weak["angle_deg"]
    ) % 180.0

    angle = min(angle, 180.0 - angle)

    direction = np.asarray(
        strong["direction"],
        dtype=float,
    )

    direction /= np.linalg.norm(direction)

    normal = np.array([
        -direction[1],
        direction[0],
    ])

    strong_points = np.array([
        strong["start"],
        strong["end"],
    ])

    weak_points = np.array([
        weak["start"],
        weak["end"],
    ])

    origin = np.asarray(strong["origin"])
    weak_midpoint = weak_points.mean(axis=0)

    distance = abs(
        np.dot(weak_midpoint - origin, normal)
    )

    strong_projection = (
        strong_points - origin
    ) @ direction

    weak_projection = (
        weak_points - origin
    ) @ direction

    s_min, s_max = sorted(strong_projection)
    w_min, w_max = sorted(weak_projection)

    intersection = max(
        0.0,
        min(s_max, w_max) - max(s_min, w_min),
    )

    shorter = min(
        s_max - s_min,
        w_max - w_min,
    )

    overlap = (
        intersection / shorter
        if shorter > 0 else 0.0
    )

    score_ratio = weak["score"] / strong["score"]

    redundant = (
        angle <= parameters["max_angle"]
        and distance <= parameters["max_distance"]
        and overlap >= parameters["min_overlap"]
        and score_ratio <= parameters["max_score_ratio"]
    )

    return {
        "angle_difference_deg": float(angle),
        "perpendicular_distance_px": float(distance),
        "longitudinal_overlap": float(overlap),
        "score_ratio": float(score_ratio),
        "redundant": bool(redundant),
    }


def suppress_boundary_candidates(
    candidates,
    parameters=None,
):
    """Remove redundant candidates without modifying geometry."""

    config = {
        **DEFAULT_NMS_PARAMETERS,
        **(parameters or {}),
    }

    ranked = sorted(
        [
            {
                **line,
                "source_ids": line.get(
                    "source_ids",
                    [line["id"]],
                ),
            }
            for line in candidates
        ],
        key=lambda line: line["score"],
        reverse=True,
    )

    retained = []
    suppressed = []

    for candidate in ranked:

        rejection = None

        for stronger in retained:

            metrics = compare_lines(
                stronger,
                candidate,
                config,
            )

            if metrics["redundant"]:

                rejection = {
                    **candidate,
                    "reason": "geometric_suppression",
                    "suppressed_by": stronger["id"],
                    "comparison": metrics,
                }

                break

        if rejection is not None:
            suppressed.append(rejection)
        else:
            retained.append(candidate)

    geometric_count = len(suppressed)

    limit = config["max_candidates"]

    for candidate in retained[limit:]:

        suppressed.append({
            **candidate,
            "reason": "candidate_count_limit",
        })

    retained = retained[:limit]

    return {
        "retained": retained,
        "suppressed": suppressed,
        "geometrically_suppressed": geometric_count,
        "count_limit_suppressed": (
            len(suppressed) - geometric_count
        ),
        "missing_proposals": limit - len(retained),
    }


# ============================================================
# Complete boundary proposal pipeline
# ============================================================

def propose_boundaries(
    mask,
    ransac_parameters=None,
    nms_parameters=None,
):
    """Generate provisional playing-area boundaries."""

    import time

    if (
        mask is None
        or mask.ndim != 2
        or mask.dtype != np.uint8
    ):
        raise ValueError(
            "Expected a single-channel uint8 surface mask."
        )

    start = time.perf_counter()

    candidates = extract_boundary_candidates(
        mask,
        ransac_parameters,
    )

    fitting_latency_ms = (
        time.perf_counter() - start
    ) * 1000

    start = time.perf_counter()

    result = suppress_boundary_candidates(
        candidates,
        nms_parameters,
    )

    suppression_latency_ms = (
        time.perf_counter() - start
    ) * 1000

    return {
        "coordinate_system": "image_pixels",
        "pipeline": "refined_ransac_to_nms",
        "merging_enabled": False,
        "ransac_parameters": {
            **DEFAULT_RANSAC_PARAMETERS,
            **(ransac_parameters or {}),
        },
        "nms_parameters": {
            **DEFAULT_NMS_PARAMETERS,
            **(nms_parameters or {}),
        },
        "candidates": candidates,
        "fitting_latency_ms": fitting_latency_ms,
        "suppression_latency_ms": suppression_latency_ms,
        **result,
    }



# ============================================================
# Editable boundary geometry
# ============================================================

def line_from_points(p1, p2):
    """Create a normalized infinite line from two points."""

    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)

    dx, dy = p2 - p1

    length = np.hypot(dx, dy)

    if length < 1e-9:
        raise ValueError("Line points must be distinct")

    a = -dy / length
    b = dx / length
    c = -(a * p1[0] + b * p1[1])

    return {
        "a": float(a),
        "b": float(b),
        "c": float(c),
    }


def intersect_lines(line1, line2, epsilon=1e-6):
    """Return the intersection of two infinite lines."""

    a1 = line1["a"]
    b1 = line1["b"]
    c1 = line1["c"]

    a2 = line2["a"]
    b2 = line2["b"]
    c2 = line2["c"]

    determinant = a1 * b2 - a2 * b1

    if abs(determinant) < epsilon:
        return None

    x = (b1 * c2 - b2 * c1) / determinant
    y = (a2 * c1 - a1 * c2) / determinant

    return [float(x), float(y)]


def translate_line(line, distance):
    """Translate a line along its unit normal."""

    return {
        "a": float(line["a"]),
        "b": float(line["b"]),
        "c": float(line["c"] - distance),
    }


def rotate_line(line, angle_deg, pivot):
    """Rotate a line around a specified image point."""

    angle = np.deg2rad(angle_deg)

    cosine = np.cos(angle)
    sine = np.sin(angle)

    a = line["a"]
    b = line["b"]
    c = line["c"]

    px, py = pivot

    new_a = a * cosine - b * sine
    new_b = a * sine + b * cosine

    new_c = (
        c + a * px + b * py
        - new_a * px - new_b * py
    )

    return {
        "a": float(new_a),
        "b": float(new_b),
        "c": float(new_c),
    }



def initialize_boundaries(candidates):
    """Order four boundary proposals into a convex quadrilateral."""

    from itertools import permutations

    if len(candidates) != 4:
        return None

    boundaries = []

    for candidate in candidates:

        p1 = np.asarray(
            candidate["start"],
            dtype=np.float64,
        )

        p2 = np.asarray(
            candidate["end"],
            dtype=np.float64,
        )

        if not (
            np.all(np.isfinite(p1))
            and np.all(np.isfinite(p2))
        ):
            return None

        if np.linalg.norm(p2 - p1) < 1e-9:
            return None

        boundaries.append({
            "source_id": candidate["id"],
            "line": line_from_points(p1, p2),
            "pivot": ((p1 + p2) / 2).tolist(),
            "start": p1.tolist(),
            "end": p2.tolist(),
            "translation_px": 0.0,
            "rotation_deg": 0.0,
        })

    best_result = None
    best_score = -np.inf

    # Fix the first boundary to eliminate cyclic duplicates.
    for remaining in permutations([1, 2, 3]):

        # Eliminate reversed duplicates.
        if remaining[0] > remaining[-1]:
            continue

        order = (0,) + remaining

        ordered = [
            boundaries[index]
            for index in order
        ]

        corners = [
            intersect_lines(
                ordered[i]["line"],
                ordered[(i + 1) % 4]["line"],
            )
            for i in range(4)
        ]

        if any(corner is None for corner in corners):
            continue

        points = np.asarray(
            corners,
            dtype=np.float64,
        )

        if not np.all(np.isfinite(points)):
            continue

        edges = np.roll(
            points, -1, axis=0
        ) - points

        lengths = np.linalg.norm(
            edges, axis=1
        )

        if np.any(lengths < 1.0):
            continue

        next_edges = np.roll(
            edges, -1, axis=0
        )

        cross_products = (
            edges[:, 0] * next_edges[:, 1]
            - edges[:, 1] * next_edges[:, 0]
        )

        # A strictly convex quadrilateral must turn
        # consistently in one direction.
        convex = (
            np.all(cross_products > 1e-6)
            or np.all(cross_products < -1e-6)
        )

        if not convex:
            continue

        # Shoelace formula
        area = 0.5 * abs(
            np.dot(
                points[:, 0],
                np.roll(points[:, 1], -1),
            )
            - np.dot(
                points[:, 1],
                np.roll(points[:, 0], -1),
            )
        )

        if area < 1.0:
            continue

        # Measure how much of each detected segment
        # lies within its reconstructed boundary.
        support_scores = []

        for i, boundary in enumerate(ordered):

            side_start = points[(i - 1) % 4]
            side_end = points[i]

            direction = side_end - side_start
            side_length = np.linalg.norm(direction)

            direction /= side_length

            t1 = np.dot(
                np.asarray(boundary["start"])
                - side_start,
                direction,
            )

            t2 = np.dot(
                np.asarray(boundary["end"])
                - side_start,
                direction,
            )

            low, high = sorted([t1, t2])

            overlap = max(
                0.0,
                min(high, side_length)
                - max(low, 0.0),
            )

            support_scores.append(
                overlap / max(high - low, 1e-9)
            )

        score = float(np.mean(support_scores))

        if score > best_score:

            best_score = score

            best_result = {
                "boundaries": [
                    {
                        **boundary,
                        "id": f"B{i + 1}",
                    }
                    for i, boundary in enumerate(ordered)
                ],
                "corners": points.tolist(),
                "area_px2": float(area),
                "support_score": score,
                "valid": True,
                "confirmed": False,
            }

    return best_result



def evaluate_quadrilateral(geometry, mask):
    """Evaluate geometric and segmentation consistency.

    This function is diagnostic only.
    It does not modify or reject boundary proposals.
    """

    import cv2

    points = np.asarray(
        geometry["corners"],
        dtype=np.float64,
    )

    if points.shape != (4, 2):
        raise ValueError("Expected four 2D corners")

    if not np.all(np.isfinite(points)):
        raise ValueError("Non-finite corner coordinates")

    if mask.ndim != 2:
        raise ValueError("Expected a single-channel mask")

    height, width = mask.shape

    if height == 0 or width == 0:
        raise ValueError("Empty segmentation mask")

    # ========================================================
    # 1. Interior angles
    # ========================================================

    angles = []

    for i in range(4):

        previous = points[(i - 1) % 4]
        current = points[i]
        following = points[(i + 1) % 4]

        v1 = previous - current
        v2 = following - current

        denominator = (
            np.linalg.norm(v1)
            * np.linalg.norm(v2)
        )

        if denominator < 1e-9:
            raise ValueError("Degenerate corner")

        cosine = np.clip(
            np.dot(v1, v2) / denominator,
            -1.0,
            1.0,
        )

        angle = np.degrees(
            np.arccos(cosine)
        )

        angles.append(float(angle))

    # ========================================================
    # 2. Quadrilateral area
    # ========================================================

    area = 0.5 * abs(
        np.dot(
            points[:, 0],
            np.roll(points[:, 1], -1),
        )
        - np.dot(
            points[:, 1],
            np.roll(points[:, 0], -1),
        )
    )

    # ========================================================
    # 3. Virtual corner distances
    # ========================================================

    corner_distances = []
    virtual_corners = []

    diagonal = np.hypot(width, height)

    for i, (x, y) in enumerate(points):

        dx = max(
            0.0,
            -x,
            x - (width - 1),
        )

        dy = max(
            0.0,
            -y,
            y - (height - 1),
        )

        distance = float(np.hypot(dx, dy))

        corner_distances.append(distance)

        if distance > 0:

            virtual_corners.append({
                "id": f"C{i + 1}",
                "position": [float(x), float(y)],
                "distance_px": distance,
                "normalized_distance": (
                    distance / diagonal
                ),
            })

    # ========================================================
    # 4. Visible quadrilateral rasterization
    # ========================================================

    if np.max(np.abs(points)) > 1e7:
        raise ValueError(
            "Corner coordinates exceed rasterization limit"
        )

    quad_mask = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    polygon = np.rint(points).astype(np.int32)

    cv2.fillConvexPoly(
        quad_mask,
        polygon,
        255,
    )

    # ========================================================
    # 5. Mask overlap
    # ========================================================

    field = mask > 0
    quad = quad_mask > 0

    intersection = int(
        np.count_nonzero(field & quad)
    )

    union = int(
        np.count_nonzero(field | quad)
    )

    field_pixels = int(
        np.count_nonzero(field)
    )

    quad_pixels = int(
        np.count_nonzero(quad)
    )

    iou = intersection / max(union, 1)

    coverage = (
        intersection / max(field_pixels, 1)
    )

    precision = (
        intersection / max(quad_pixels, 1)
    )

    # ========================================================
    # 6. Evaluation result
    # ========================================================

    return {
        "interior_angles_deg": angles,
        "angle_sum_deg": float(sum(angles)),
        "min_angle_deg": min(angles),
        "max_angle_deg": max(angles),
        "area_px2": float(area),
        "visible_quad_pixels": quad_pixels,
        "field_mask_pixels": field_pixels,
        "intersection_pixels": intersection,
        "iou": float(iou),
        "mask_coverage": float(coverage),
        "geometry_precision": float(precision),
        "virtual_corner_count": len(virtual_corners),
        "virtual_corners": virtual_corners,
        "max_virtual_distance_px": max(
            corner_distances
        ),
        "mean_virtual_distance_normalized": (
            float(np.mean(corner_distances))
            / diagonal
        ),
        "support_score": geometry.get(
            "support_score"
        ),
    }

def initialize_editable_geometry(geometry):
    """Preserve the original automatic geometry for editing."""

    if geometry is None:
        return None

    editable = deepcopy(geometry)

    for boundary in editable["boundaries"]:

        boundary["original_line"] = deepcopy(
            boundary["line"]
        )

        boundary["translation_px"] = 0.0
        boundary["rotation_deg"] = 0.0

    editable["confirmed"] = False

    return editable

def recalculate_boundary_geometry(geometry):
    """Recalculate corners and validate the quadrilateral."""

    boundaries = geometry["boundaries"]

    if len(boundaries) != 4:
        return False

    corners = []

    # Intersect each boundary with its next neighbour.
    for index in range(4):

        current = boundaries[index]["line"]

        following = boundaries[
            (index + 1) % 4
        ]["line"]

        corner = intersect_lines(
            current,
            following,
        )

        if corner is None:
            return False

        corners.append(corner)

    points = np.asarray(
        corners,
        dtype=np.float64,
    )

    # Reject non-finite intersections.
    if not np.all(np.isfinite(points)):
        return False

    # Calculate the four edge vectors.
    edges = np.roll(
        points, -1, axis=0
    ) - points

    lengths = np.linalg.norm(
        edges, axis=1
    )

    # Reject collapsed edges.
    if np.any(lengths < 1.0):
        return False

    # Check convexity using consecutive cross products.
    following_edges = np.roll(
        edges, -1, axis=0
    )

    cross_products = (
        edges[:, 0] * following_edges[:, 1]
        - edges[:, 1] * following_edges[:, 0]
    )

    convex = (
        np.all(cross_products > 1e-6)
        or np.all(cross_products < -1e-6)
    )

    if not convex:
        return False

    # Calculate area using the shoelace formula.
    x = points[:, 0]
    y = points[:, 1]

    area = 0.5 * abs(
        np.sum(
            x * np.roll(y, -1)
            - y * np.roll(x, -1)
        )
    )

    if area < 1.0:
        return False

    geometry["corners"] = points.tolist()

    geometry["area_px2"] = float(area)

    geometry["valid"] = True
    geometry["confirmed"] = False

    return True

def adjust_boundary(
    geometry,
    index,
    translation_px=None,
    rotation_deg=None,
):
    """Adjust one boundary relative to its original line."""

    if geometry is None:
        return None

    if not 0 <= index < 4:
        return None

    # Preserve the previous valid geometry.
    updated = deepcopy(geometry)

    boundary = updated["boundaries"][index]

    if translation_px is not None:

        boundary["translation_px"] = float(
            translation_px
        )

    if rotation_deg is not None:

        boundary["rotation_deg"] = float(
            rotation_deg
        )

    translation = boundary["translation_px"]
    rotation = boundary["rotation_deg"]

    if not np.all(
        np.isfinite([translation, rotation])
    ):
        return None

    # Always start from the original automatic line.
    original = deepcopy(
        boundary["original_line"]
    )

    # Step 1: Rotate around the original pivot.
    rotated = rotate_line(
        original,
        rotation,
        boundary["pivot"],
    )

    # Step 2: Translate perpendicular to the rotated line.
    boundary["line"] = translate_line(
        rotated,
        translation,
    )

    # Step 3: Recalculate all intersections.
    valid = recalculate_boundary_geometry(
        updated
    )

    if not valid:
        return None

    # Existing support score describes automatic initialization.
    updated["manually_adjusted"] = any(
        b["translation_px"] != 0.0
        or b["rotation_deg"] != 0.0
        for b in updated["boundaries"]
    )

    return updated

def initialize_manual_geometry(mask):
    """Create four provisional editable boundaries."""

    height, width = mask.shape[:2]

    if height < 2 or width < 2:
        return None

    # Initialize from the selected surface, if available.
    if np.any(mask):

        x, y, w, h = cv2.boundingRect(mask)

        initialization = "surface_bounding_box"

    else:

        # No surface selected: use an inset camera rectangle.
        x = round(width * 0.1)
        y = round(height * 0.1)

        w = width - 2 * x
        h = height - 2 * y

        initialization = "camera_frame"

    # Handle degenerate surface selections.
    if w < 2 or h < 2:

        x, y = 0, 0
        w, h = width, height

        initialization = "camera_frame"

    # Four ordered corners in original image coordinates.
    corners = [
        [float(x), float(y)],
        [float(x + w - 1), float(y)],
        [float(x + w - 1), float(y + h - 1)],
        [float(x), float(y + h - 1)],
    ]

    boundaries = []

    for index in range(4):

        start = corners[(index - 1) % 4]
        end = corners[index]

        line = line_from_points(start, end)

        pivot = [
            (start[0] + end[0]) / 2,
            (start[1] + end[1]) / 2,
        ]

        boundaries.append({
            "id": f"B{index + 1}",
            "source_id": None,
            "line": line,
            "pivot": pivot,
            "start": start.copy(),
            "end": end.copy(),
            "translation_px": 0.0,
            "rotation_deg": 0.0,
        })

    geometry = {
        "boundaries": boundaries,
        "corners": corners,
        "support_score": None,
        "initialization_method": initialization,
        "manual_fallback": True,
        "valid": True,
        "confirmed": False,
    }

    if not recalculate_boundary_geometry(geometry):
        return None

    return geometry

def create_field_mask(geometry, image_shape):
    """Rasterize the valid playing-area quadrilateral."""

    height, width = image_shape[:2]

    if geometry is None:
        raise ValueError("No field geometry available")

    if not geometry.get("valid", False):
        raise ValueError("Invalid field geometry")

    points = np.asarray(
        geometry["corners"],
        dtype=np.float64,
    )

    if points.shape != (4, 2):
        raise ValueError("Expected four field corners")

    if not np.all(np.isfinite(points)):
        raise ValueError("Non-finite corner coordinates")

    # Protect against extreme numerical coordinates.
    if np.max(np.abs(points)) > 1e8:
        raise ValueError("Extreme corner coordinates")

    mask = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    # Camera image rectangle.
    frame_polygon = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ], dtype=np.float32)

    # Clip the quadrilateral to the visible camera area.
    area, visible_polygon = cv2.intersectConvexConvex(
        points.astype(np.float32),
        frame_polygon,
    )

    if (
        area <= 0
        or visible_polygon is None
        or len(visible_polygon) < 3
    ):
        return mask

    visible_polygon = np.rint(
        visible_polygon
    ).astype(np.int32)

    cv2.fillConvexPoly(
        mask,
        visible_polygon,
        255,
    )

    return mask