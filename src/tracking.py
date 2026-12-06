
from dataclasses import dataclass, asdict

from src.field_filter import FieldFilter


@dataclass
class TrackedPlayer:
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    ground_point: tuple[float, float]
    confidence: float


@dataclass
class TrackingFrame:
    frame_index: int
    timestamp_s: float
    players: list[TrackedPlayer]

    def to_dict(self):
        return asdict(self)


def extract_tracking_frame(
    result,
    frame_index,
    timestamp_s,
):
    """Extract standardized observations from tracking results."""

    tracking_frame = TrackingFrame(
        frame_index=int(frame_index),
        timestamp_s=float(timestamp_s),
        players=[],
    )

    boxes = result.boxes

    if (
        boxes is None
        or len(boxes) == 0
        or boxes.id is None
    ):
        return tracking_frame

    coordinates = boxes.xyxy.cpu().numpy()
    track_ids = boxes.id.int().cpu().tolist()
    confidences = boxes.conf.cpu().tolist()

    for box, track_id, confidence in zip(
        coordinates,
        track_ids,
        confidences,
    ):

        try:
            ground_point = (
                FieldFilter.ground_contact_point(box)
            )

        except (ValueError, TypeError):
            continue

        player = TrackedPlayer(
            track_id=track_id,
            bbox_xyxy=tuple(map(float, box)),
            ground_point=ground_point,
            confidence=float(confidence),
        )

        tracking_frame.players.append(player)

    return tracking_frame
