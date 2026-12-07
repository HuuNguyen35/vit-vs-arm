"""
Intel RealSense D435i acquisition.

Provides color frames with depth aligned to the color camera, the active
color intrinsics, and the depth scale. Stream setup and alignment follow
tests/cam_test.py, tests/cam_intrinsic_test.py and tests/depth_test.py.
"""

from dataclasses import dataclass, asdict

import numpy as np
import pyrealsense2 as rs


@dataclass(frozen=True)
class CameraIntrinsics:
    """Color camera intrinsics (pixels) for the active stream profile."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    model: str
    coeffs: tuple

    def as_dict(self):
        """Return the intrinsics as a plain dict (coeffs as a list)."""
        data = asdict(self)
        data["coeffs"] = list(self.coeffs)
        return data


@dataclass
class Frame:
    """One color frame with depth aligned to it."""

    color: np.ndarray            # (H, W, 3) uint8, BGR
    depth_frame: rs.depth_frame  # aligned to color; use get_distance(u, v)
    depth_m: np.ndarray          # (H, W) float32, meters, 0 = no data
    timestamp_ms: float          # device timestamp of the color frame
    frame_number: int


class RealSenseCamera:
    """
    D435i color + aligned depth stream.

    Args:
        width: Stream width in px.
        height: Stream height in px.
        fps: Frame rate for both streams.
        warmup_frames: Frames discarded at start so auto-exposure settles.
        timeout_ms: Per-frame wait limit in milliseconds.

    Usage:
        with RealSenseCamera() as cam:
            K = cam.get_intrinsics()
            frame = cam.read()
    """

    def __init__(
        self,
        width=640,
        height=480,
        fps=30,
        warmup_frames=30,
        timeout_ms=5000
    ):
        self.width = width
        self.height = height
        self.fps = fps
        self.warmup_frames = warmup_frames
        self.timeout_ms = timeout_ms

        self._pipeline = None
        self._align = None
        self._intrinsics = None
        self._depth_scale = None

    # Lifecycle

    def start(self):
        """Open the streams and warm up the camera; no-op if already started.

        Returns:
            self, so it can be used as a context manager.
        """
        if self._pipeline is not None:
            return self

        config = rs.config()

        config.enable_stream(
            rs.stream.color,
            self.width,
            self.height,
            rs.format.bgr8,
            self.fps
        )

        config.enable_stream(
            rs.stream.depth,
            self.width,
            self.height,
            rs.format.z16,
            self.fps
        )

        pipeline = rs.pipeline()
        profile = pipeline.start(config)

        try:
            # Depth units (meters per z16 count)
            depth_sensor = profile.get_device().first_depth_sensor()
            self._depth_scale = depth_sensor.get_depth_scale()

            # Color intrinsics; aligned depth shares this geometry
            color_profile = profile.get_stream(rs.stream.color)
            intr = color_profile.as_video_stream_profile().get_intrinsics()

            self._intrinsics = CameraIntrinsics(
                width=intr.width,
                height=intr.height,
                fx=intr.fx,
                fy=intr.fy,
                cx=intr.ppx,
                cy=intr.ppy,
                model=str(intr.model),
                coeffs=tuple(intr.coeffs)
            )

            # Register depth to the color image
            self._align = rs.align(rs.stream.color)

            self._pipeline = pipeline

            # Let auto-exposure settle
            for _ in range(self.warmup_frames):
                pipeline.wait_for_frames(self.timeout_ms)

        except Exception:
            pipeline.stop()
            self._pipeline = None
            raise

        return self

    def stop(self):
        """Close the streams; safe to call when not started."""
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    # Acquisition

    def read(self):
        """Block until the next color frame with aligned depth arrives.

        Returns:
            A Frame whose color and depth_m arrays are copies owned by the caller.

        Raises:
            RuntimeError: If the camera is not started, a frame times out, or
                the color or depth frame is missing.
        """
        if self._pipeline is None:
            raise RuntimeError("Camera not started")

        frames = self._pipeline.wait_for_frames(self.timeout_ms)
        aligned = self._align.process(frames)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()

        if not color_frame or not depth_frame:
            raise RuntimeError("Missing color or depth frame")

        # Copy so the arrays outlive the SDK frame buffers
        color = np.array(color_frame.get_data(), copy=True)
        depth_raw = np.asanyarray(depth_frame.get_data())
        depth_m = depth_raw.astype(np.float32) * self._depth_scale

        return Frame(
            color=color,
            depth_frame=depth_frame,
            depth_m=depth_m,
            timestamp_ms=color_frame.get_timestamp(),
            frame_number=color_frame.get_frame_number()
        )

    # Calibration

    def get_intrinsics(self):
        """Return the color-stream CameraIntrinsics (also valid for aligned depth).

        Raises:
            RuntimeError: If the camera is not started.
        """
        if self._intrinsics is None:
            raise RuntimeError("Camera not started")
        return self._intrinsics

    @property
    def depth_scale(self):
        """Meters per raw z16 depth count (0.001 for the D435i)."""
        if self._depth_scale is None:
            raise RuntimeError("Camera not started")
        return self._depth_scale
