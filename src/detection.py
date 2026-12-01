
from ultralytics import YOLO
import numpy as np


class PersonDetector:
    def __init__(
        self,
        model_path: str = "models/yolo11n.pt",
        device: int | str = 0,
        imgsz: int = 1920,
        conf: float = 0.25,
    ):
        self.model = YOLO(model_path)
        self.device = device
        self.imgsz = imgsz
        self.conf = conf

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
