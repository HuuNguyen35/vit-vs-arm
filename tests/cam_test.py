"""Smoke test: the D435i delivers both a color and a depth frame."""

import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

pipeline.start(config)

try:
    frames = pipeline.wait_for_frames()

    print("Color:", bool(frames.get_color_frame()))
    print("Depth:", bool(frames.get_depth_frame()))
finally:
    # Release the camera even if wait_for_frames times out
    pipeline.stop()
