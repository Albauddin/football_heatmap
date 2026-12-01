
import cv2


class FrameSource:
    def __init__(self, source: str | int):
        self.source = source
        self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(
                f"Cannot open video source: {source}"
            )

    def read(self):
        return self.cap.read()

    def get_properties(self):
        return {
            "width": int(
                self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            ),
            "height": int(
                self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            ),
            "fps": self.cap.get(cv2.CAP_PROP_FPS),
            "frame_count": int(
                self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
            ),
        }

    def release(self):
        self.cap.release()
