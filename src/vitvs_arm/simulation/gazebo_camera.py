
"""
Gazebo RGB-D camera receiver.

Subscribes to Gazebo Transport:
    /camera/image
    /camera/depth_image
    /camera/camera_info

Returns synchronized RGB-D frames and camera calibration.

Run:
    PYTHONPATH=src python3 -m vitvs_arm.simulation.gazebo_camera
"""

from collections import deque
from dataclasses import dataclass
from threading import Condition
from typing import Optional

import numpy as np

from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image
from gz.msgs10.camera_info_pb2 import CameraInfo

PIXEL_FORMATS = (
    Image.DESCRIPTOR
    .fields_by_name["pixel_format_type"]
    .enum_type.values_by_name
)

RGB_INT8 = PIXEL_FORMATS["RGB_INT8"].number
R_FLOAT32 = PIXEL_FORMATS["R_FLOAT32"].number


@dataclass
class CameraCalibration:
    width: int
    height: int
    K: np.ndarray
    P: np.ndarray
    R: np.ndarray
    distortion: np.ndarray


@dataclass
class RGBDFrame:
    rgb: np.ndarray
    depth: np.ndarray
    rgb_timestamp: float
    depth_timestamp: float

    @property
    def timestamp(self) -> float:
        return 0.5 * (self.rgb_timestamp + self.depth_timestamp)


class GazeboDepthFrame:
    """RealSense-compatible interface for a Gazebo depth image."""

    def __init__(self, depth):
        self._depth = depth

    def get_width(self):
        return self._depth.shape[1]

    def get_height(self):
        return self._depth.shape[0]

    def get_distance(self, u, v):
        if not (0 <= u < self.get_width()):
            return 0.0

        if not (0 <= v < self.get_height()):
            return 0.0

        value = float(self._depth[v, u])

        if not np.isfinite(value) or value <= 0:
            return 0.0

        return value


class GazeboRGBDCamera:
    """Receive and decode synchronized Gazebo RGB-D frames."""

    def __init__(
        self,
        rgb_topic: str = "/camera/image",
        depth_topic: str = "/camera/depth_image",
        info_topic: str = "/camera/camera_info",
        max_timestamp_difference: float = 0.025,
    ):
        self.rgb_topic = rgb_topic
        self.depth_topic = depth_topic
        self.info_topic = info_topic
        self.max_timestamp_difference = max_timestamp_difference

        self.node = Node()
        self.condition = Condition()

        self.rgb_buffer = deque(maxlen=5)
        self.depth_buffer = deque(maxlen=5)

        self.calibration: Optional[CameraCalibration] = None
        self.last_pair_timestamps = None
        self.last_error = None

        self.rgb_subscribed = self.node.subscribe(
            Image, self.rgb_topic, self._on_rgb
        )

        self.depth_subscribed = self.node.subscribe(
            Image, self.depth_topic, self._on_depth
        )

        self.info_subscribed = self.node.subscribe(
            CameraInfo, self.info_topic, self._on_camera_info
        )

        if not all((
            self.rgb_subscribed,
            self.depth_subscribed,
            self.info_subscribed,
        )):
            raise RuntimeError(
                "Failed to subscribe to one or more Gazebo camera topics."
            )

    @staticmethod
    def _timestamp(msg) -> float:
        stamp = msg.header.stamp
        return float(stamp.sec) + float(stamp.nsec) * 1e-9

    @staticmethod
    def _decode_image(msg: Image) -> np.ndarray:
        """Decode a Gazebo image using its pixel format and row stride."""

        width = msg.width
        height = msg.height
        step = msg.step

        if width <= 0 or height <= 0 or step <= 0:
            raise ValueError("Invalid image dimensions or row stride.")

        raw = np.frombuffer(msg.data, dtype=np.uint8)

        if raw.size < height * step:
            raise ValueError(
                f"Incomplete image buffer: {raw.size} bytes, "
                f"expected at least {height * step}."
            )

        rows = raw[:height * step].reshape(height, step)

        if msg.pixel_format_type == RGB_INT8:
            bytes_per_pixel = 3
            expected_step = width * bytes_per_pixel

            if step < expected_step:
                raise ValueError("RGB row stride is too small.")

            return (
                rows[:, :expected_step]
                .copy()
                .reshape(height, width, 3)
            )

        if msg.pixel_format_type == R_FLOAT32:
            bytes_per_pixel = 4
            expected_step = width * bytes_per_pixel

            if step < expected_step:
                raise ValueError("Depth row stride is too small.")

            depth_bytes = rows[:, :expected_step].copy()

            # Gazebo is running on little-endian x86 Linux.
            return depth_bytes.view("<f4").reshape(height, width)

        raise ValueError(
            f"Unsupported pixel format: {msg.pixel_format_type}"
        )

    def _on_rgb(self, msg: Image):
        try:
            if msg.pixel_format_type != RGB_INT8:
                raise ValueError("RGB topic did not publish RGB_INT8.")

            frame = (
                self._timestamp(msg),
                self._decode_image(msg),
            )

            with self.condition:
                self.rgb_buffer.append(frame)
                self.condition.notify_all()

        except Exception as exc:
            with self.condition:
                self.last_error = exc
                self.condition.notify_all()

    def _on_depth(self, msg: Image):
        try:
            if msg.pixel_format_type != R_FLOAT32:
                raise ValueError("Depth topic did not publish R_FLOAT32.")

            frame = (
                self._timestamp(msg),
                self._decode_image(msg),
            )

            with self.condition:
                self.depth_buffer.append(frame)
                self.condition.notify_all()

        except Exception as exc:
            with self.condition:
                self.last_error = exc
                self.condition.notify_all()

    def _on_camera_info(self, msg: CameraInfo):
        try:
            calibration = CameraCalibration(
                width=msg.width,
                height=msg.height,
                K=np.asarray(
                    msg.intrinsics.k, dtype=np.float64
                ).reshape(3, 3),
                P=np.asarray(
                    msg.projection.p, dtype=np.float64
                ).reshape(3, 4),
                R=np.asarray(
                    msg.rectification_matrix, dtype=np.float64
                ).reshape(3, 3),
                distortion=np.asarray(
                    msg.distortion.k, dtype=np.float64
                ),
            )

            with self.condition:
                self.calibration = calibration
                self.condition.notify_all()

        except Exception as exc:
            with self.condition:
                self.last_error = exc
                self.condition.notify_all()

    def wait_for_calibration(self, timeout: float = 10.0):
        """Wait until camera calibration becomes available."""

        with self.condition:
            available = self.condition.wait_for(
                lambda: self.calibration is not None
                or self.last_error is not None,
                timeout=timeout,
            )

            if self.last_error is not None:
                raise RuntimeError(
                    "Camera calibration callback failed."
                ) from self.last_error

            if not available:
                raise TimeoutError(
                    "Timed out waiting for camera calibration."
                )

            return self.calibration

    def wait_for_frame(self, timeout: float = 2.0) -> RGBDFrame:
        """
        Return a new RGB-D pair with sufficiently close timestamps.

        Each returned frame uses a distinct RGB and depth message.
        """

        with self.condition:
            deadline = __import__("time").monotonic() + timeout

            while True:
                if self.last_error is not None:
                    raise RuntimeError(
                        "Camera image callback failed."
                    ) from self.last_error

                if self.rgb_buffer and self.depth_buffer:
                    candidates = [
                        (abs(rgb[0] - depth[0]), rgb, depth)
                        for rgb in self.rgb_buffer
                        for depth in self.depth_buffer
                    ]

                    candidates.sort(key=lambda item: item[0])

                    for difference, rgb, depth in candidates:
                        timestamps = (rgb[0], depth[0])

                        if difference > self.max_timestamp_difference:
                            break

                        if self.last_pair_timestamps is not None:
                            if (
                                rgb[0] <= self.last_pair_timestamps[0]
                                or depth[0] <= self.last_pair_timestamps[1]
                            ):
                                continue

                        self.last_pair_timestamps = timestamps

                        return RGBDFrame(
                            rgb=rgb[1],
                            depth=depth[1],
                            rgb_timestamp=rgb[0],
                            depth_timestamp=depth[0],
                        )

                remaining = deadline - __import__("time").monotonic()

                if remaining <= 0:
                    raise TimeoutError(
                        "Timed out waiting for synchronized RGB-D frames."
                    )

                self.condition.wait(timeout=remaining)



def main():
    import matplotlib.pyplot as plt

    print("Initializing Gazebo RGB-D camera...")

    camera = GazeboRGBDCamera()

    print("Subscribed to:")
    print(f"  RGB:   {camera.rgb_topic}")
    print(f"  Depth: {camera.depth_topic}")
    print(f"  Info:  {camera.info_topic}")

    calibration = camera.wait_for_calibration()

    print("\nCamera calibration:")
    print(f"  Resolution: {calibration.width}x{calibration.height}")
    print(f"  K:\n{calibration.K}")
    print(f"  Distortion: {calibration.distortion}")

    # Create live RGB-D visualization.
    plt.ion()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.canvas.manager.set_window_title("Gazebo RGB-D Camera")

    rgb_ax, depth_ax = axes

    rgb_display = rgb_ax.imshow(
        np.zeros(
            (calibration.height, calibration.width, 3),
            dtype=np.uint8,
        )
    )
    rgb_ax.set_title("RGB Camera")
    rgb_ax.axis("off")

    initial_depth = np.ma.masked_all(
        (calibration.height, calibration.width)
    )

    depth_display = depth_ax.imshow(
        initial_depth,
        cmap="turbo",
        vmin=0.0,
        vmax=10.0,
    )
    depth_ax.set_title("Depth (meters)")
    depth_ax.axis("off")

    colorbar = fig.colorbar(
        depth_display,
        ax=depth_ax,
        fraction=0.046,
        pad=0.04,
    )
    colorbar.set_label("Distance (m)")

    depth_text = fig.text(
        0.5,
        0.02,
        "",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    plt.show(block=False)

    print("\nWaiting for RGB-D frames...")
    print("Close the visualization window or press Ctrl+C to stop.")

    count = 0

    try:
        while plt.fignum_exists(fig.number):
            frame = camera.wait_for_frame(timeout=5.0)
            count += 1

            # Update RGB image.
            rgb_display.set_data(frame.rgb)

            # Mask invalid depth values.
            valid_mask = (
                np.isfinite(frame.depth)
                & (frame.depth > 0)
            )

            depth = np.ma.masked_where(
                ~valid_mask,
                frame.depth,
            )

            # Update depth image.
            depth_display.set_data(depth)

            if np.any(valid_mask):
                valid_depth = frame.depth[valid_mask]

                min_depth = float(valid_depth.min())
                max_depth = float(valid_depth.max())
                center_depth = float(frame.depth[
                    calibration.height // 2,
                    calibration.width // 2,
                ])

                depth_text.set_text(
                    f"Min: {min_depth:.2f} m    "
                    f"Center: {center_depth:.2f} m    "
                    f"Max: {max_depth:.2f} m"
                )

            # Refresh visualization.
            fig.canvas.draw_idle()
            plt.pause(0.001)

            if count % 30 == 0:
                print(
                    f"\nReceived {count} synchronized frames"
                )
                print(f"  RGB shape:   {frame.rgb.shape}")
                print(f"  RGB dtype:   {frame.rgb.dtype}")
                print(f"  Depth shape: {frame.depth.shape}")
                print(f"  Depth dtype: {frame.depth.dtype}")
                print(
                    f"  Timestamp difference: "
                    f"{abs(frame.rgb_timestamp - frame.depth_timestamp):.6f} s"
                )

    except KeyboardInterrupt:
        print("\nStopping camera receiver.")

    except TimeoutError as exc:
        print(f"\nCamera timeout: {exc}")

    finally:
        plt.close(fig)
        print("Camera receiver stopped.")


if __name__ == "__main__":
    main()