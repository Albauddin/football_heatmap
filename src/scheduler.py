
import time
import math


class FrameScheduler:

    def __init__(self, source_fps, target_fps=30):
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("Invalid source FPS")

        if not math.isfinite(target_fps) or target_fps <= 0:
            raise ValueError("Invalid target FPS")

        self.source_fps = source_fps
        self.target_fps = min(target_fps, source_fps)

        self.start_time = None
        self.last_slot = -1

    def should_process(self, frame_index):
        if self.start_time is None:
            self.start_time = time.perf_counter()

        frame_timestamp = frame_index / self.source_fps

        slot = int(frame_timestamp * self.target_fps)

        # Skip frames within an already selected interval.
        if slot <= self.last_slot:
            return False

        elapsed = time.perf_counter() - self.start_time

        # Skip outdated frames to avoid accumulating delay.
        if elapsed >= frame_timestamp + 1 / self.target_fps:
            return False

        # Wait until the scheduled presentation time.
        delay = frame_timestamp - elapsed

        if delay > 0:
            time.sleep(delay)

        self.last_slot = slot

        return True
