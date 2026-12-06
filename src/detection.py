
from ultralytics import YOLO
import numpy as np


class PersonDetector:
    def __init__(
        self,
        model_path: str = "models/yolo11n.pt",
        device: int | str = 0,
        imgsz: int = 1920,
        conf: float = 0.25,
        track_conf: float = 0.1,
        tracker: str = "bytetrack.yaml",
    ):
        self.model = YOLO(model_path)
        self.device = device
        self.imgsz = imgsz
        self.conf = conf
        self.track_conf = track_conf
        self.tracker = tracker

    def detect(self, frame: np.ndarray):
        results = self.model.predict(
            source=frame,
            device=self.device,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=[0],
            verbose=False,
        )

        return results[0]

    def track(self, frame: np.ndarray):
        results = self.model.track(
            source=frame,
            device=self.device,
            imgsz=self.imgsz,
            conf=self.track_conf,
            classes=[0],
            tracker=self.tracker,
            persist=True,
            verbose=False,
        )

        return results[0]
