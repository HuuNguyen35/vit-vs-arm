import numpy as np
import pyrealsense2 as rs
import cv2

pipeline = rs.pipeline() # creates an object responsible for mananging cam streaming and acquiring frames
config = rs.config() # creates an object describing the streams we want to request

config.enable_stream(
    rs.stream.color,
    640,
    480,
    rs.format.bgr8,
    30
)

config.enable_stream(
    rs.stream.depth,
    640,
    480,
    rs.format.z16,
    30
)

# Start camera
profile = pipeline.start(config)

try:
    align = rs.align(rs.stream.color)
    while True:
        frames =  pipeline.wait_for_frames()

        # Perform frame alignment
        aligned_frames = align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        # Validate frames
        if not color_frame or not depth_frame:
            raise RuntimeError("Missing cam frames")

        # Convert to NP
        color_image = np.asanyarray(color_frame.get_data())
        depth_raw = np.asanyarray(depth_frame.get_data())

        # Get image dimension
        height, width = depth_raw.shape

        # Get center
        u = width //2
        v = height //2

        # RealSense SDK depth lookup
        Z_sdk = depth_frame.get_distance(u, v)

        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_raw, alpha = 0.03),
            cv2.COLORMAP_JET
        )

        # Draw center point on depth_colormap 
        cv2.circle(
            depth_colormap,
            (u, v),
            5,
            (0, 255, 0),
            -1
        )

        # Draw center point on color image
        cv2.circle(
            color_image,
            (u, v),
            5,
            (0, 255, 0),
            -1
        )

        # Create depth label
        if Z_sdk > 0:
            depth_text = f"Depth: {Z_sdk:.3f} m"
        else:
            depth_text = "Depth: Invalid"

        # Display depth measurement
        cv2.putText(
            depth_colormap,
            depth_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        overlay = cv2.addWeighted(
            color_image,
            0.5,
            depth_colormap,
            0.5,
            0
        )

        # Display live video streams
        cv2.imshow("Color Stream", color_image)
        cv2.imshow("Depth Stream", depth_colormap)
        cv2.imshow("RGB-Depth Overlay", overlay)


        # Press q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()