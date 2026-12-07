import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(
    rs.stream.color,
    640, 480,
    rs.format.bgr8,
    30
)

profile = pipeline.start(config)

try:
    color_profile = profile.get_stream(rs.stream.color)
    intrinsics = color_profile.as_video_stream_profile().get_intrinsics()

    print("Width:", intrinsics.width)
    print("Height:", intrinsics.height)

    print("fx:", intrinsics.fx)
    print("fy:", intrinsics.fy)
    print("cx:", intrinsics.ppx)
    print("cy:", intrinsics.ppy)

    print("Distortion model:", intrinsics.model)
    print("Distortion coefficients:", intrinsics.coeffs)

finally:
    pipeline.stop()