import cv2

from src.field_filter import FieldFilter


def draw_detection_points(frame, result):
    """Draw ground-contact points and tracking IDs."""

    annotated = frame.copy()

    if result.boxes is None or len(result.boxes) == 0:
        return annotated

    height, width = frame.shape[:2]

    boxes = result.boxes.xyxy.cpu().numpy()

    if result.boxes.id is not None:

        track_ids = (
            result.boxes.id.int().cpu().tolist()
        )

    else:

        track_ids = [None] * len(boxes)

    for box, track_id in zip(boxes, track_ids):

        try:
            x, y = FieldFilter.ground_contact_point(box)

        except (ValueError, TypeError):
            continue

        if y == height:
            y = height - 1

        if not (0 <= x < width and 0 <= y < height):
            continue

        x = int(x)
        y = int(y)

        # Ground-contact marker.
        cv2.circle(
            annotated,
            (x, y),
            5,
            (0, 0, 0),
            -1,
        )

        cv2.circle(
            annotated,
            (x, y),
            3,
            (0, 255, 255),
            -1,
        )

        if track_id is None:
            continue

        label = str(track_id)
        position = (x + 7, y - 5)

        # Black outline for readability.
        cv2.putText(
            annotated,
            label,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )

        cv2.putText(
            annotated,
            label,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated