"""
Camera velocity jog test: checks the Pi's camera-velocity -> joint mapping.

Sends ONE known camera velocity (e.g. +vx only) to robot_controller on the Pi
for a fixed time, then STOP, and measures how the image moved. A correct
mapping moves the camera only along the commanded axis, so the image should
change in one way only (see the table). No IBVS, no DINOv2.

Run from the repo root with the camera plugged in, robot_controller running
on the Pi, and a hand on the space bar:
    .venv\\Scripts\\python.exe tests\\camera_velocity_jog_test.py [--host tinpi.local]
        [--speed 0.02] [--wspeed 0.1] [--duration 1.0] [--settle 1.0] [--dry-run]

Keys (in the window):
    1 2 3 4 5 6    jog +vx +vy +vz +wx +wy +wz
    ! @ # $ % ^    (shift + 1-6) jog the same axis in the negative direction
    space          STOP now
    q              STOP and quit

Expected image motion for a POSITIVE jog (camera optical frame:
x right, y down, z forward; image dx > 0 = content moves right, dy > 0 =
content moves down, rot > 0 = content turns clockwise on screen):
    +vx  camera moves right     -> dx < 0
    +vy  camera moves down      -> dy < 0
    +vz  camera moves forward   -> scale > 1 (zoom in)
    +wx  camera tilts up        -> dy > 0
    +wy  camera pans right      -> dx < 0
    +wz  camera rolls clockwise (seen from behind) -> rot < 0
The other numbers should stay near 0 (dx, dy, rot) or 1 (scale). A 5-joint
arm cannot do every axis cleanly, so some leakage is expected; a WRONG sign
or a different axis moving most means the mapping is wrong.

Image motion comes from ORB features + a RANSAC similarity fit between the
frame before the jog and a frame --settle seconds after STOP. Needs some
texture in view.
"""

import argparse
import time
from types import SimpleNamespace

import cv2
import numpy as np

from vitvs_arm.camera.realsense import RealSenseCamera
from vitvs_arm.comms.dry_run_link import DryRunLink
from vitvs_arm.comms.tcp_link import TCPLink

WINDOW = "camera velocity jog test"

AXES = ("vx", "vy", "vz", "wx", "wy", "wz")
POSITIVE_KEYS = {ord(str(i + 1)): i for i in range(6)}
NEGATIVE_KEYS = {ord(c): i for i, c in enumerate("!@#$%^")}

# Which image measurement each axis should move, and its sign for a positive jog
EXPECTED = {
    "vx": ("dx", -1), "vy": ("dy", -1), "vz": ("scale", +1),
    "wx": ("dy", +1), "wy": ("dx", -1), "wz": ("rot", -1),
}


def parse_args():
    p = argparse.ArgumentParser(description="Send one known camera velocity to the Pi and measure the image motion")
    p.add_argument("--host", default="tinpi.local", help="Pi address (robot_controller TCP server)")
    p.add_argument("--tcp-port", type=int, default=5000)
    p.add_argument("--dry-run", action="store_true", help="print the messages instead of sending them")
    p.add_argument("--speed", type=float, default=0.02, help="linear jog speed in m/s (default 0.02)")
    p.add_argument("--wspeed", type=float, default=0.1, help="angular jog speed in rad/s (default 0.1)")
    p.add_argument("--duration", type=float, default=1.0, help="seconds the velocity is held (default 1.0)")
    p.add_argument("--settle", type=float, default=1.0,
                   help="seconds after STOP before the 'after' image is taken (default 1.0)")
    args = p.parse_args()
    for name in ("speed", "wspeed", "duration"):
        if not getattr(args, name) > 0:
            p.error(f"--{name} must be > 0")
    if args.settle < 0:
        p.error("--settle must be >= 0")
    return args


def velocity_result(v):
    """Object with the fields the links read from a pipeline StepResult."""
    return SimpleNamespace(converged=False, valid=True, v=np.asarray(v, dtype=float), reason="jog test")


def image_motion(before_bgr, after_bgr):
    """Similarity transform from the 'before' to the 'after' image.

    Returns:
        dict with dx, dy (px, image center), scale, rot (deg, + = clockwise on
        screen) and inliers, or None if too few features matched.
    """
    orb = cv2.ORB_create(1500)
    g0 = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY)
    k0, d0 = orb.detectAndCompute(g0, None)
    k1, d1 = orb.detectAndCompute(g1, None)
    if d0 is None or d1 is None:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    if len(matches) < 10:
        return None
    p0 = np.float32([k0[m.queryIdx].pt for m in matches])
    p1 = np.float32([k1[m.trainIdx].pt for m in matches])
    M, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inliers is None or inliers.sum() < 10:
        return None

    scale = float(np.hypot(M[0, 0], M[1, 0]))
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))   # image y is down, so + = clockwise
    # Shift of the image center, so a pure zoom or roll gives dx = dy = 0
    h, w = g0.shape
    center = np.array([w / 2, h / 2, 1.0])
    moved = M @ center
    return {"dx": float(moved[0] - w / 2), "dy": float(moved[1] - h / 2),
            "scale": scale, "rot": rot, "inliers": int(inliers.sum())}


def verdict(axis, sign, motion):
    """PASS / WRONG SIGN / TOO SMALL for the measurement the axis should move."""
    key, expected_sign = EXPECTED[axis]
    value = motion[key] - 1.0 if key == "scale" else motion[key]
    threshold = {"dx": 3.0, "dy": 3.0, "scale": 0.01, "rot": 0.5}[key]
    if abs(value) < threshold:
        return f"TOO SMALL ({key} barely changed)"
    return "PASS" if np.sign(value) == expected_sign * sign else f"WRONG SIGN on {key}"


def center_depth(frame):
    """Median valid depth (m) in the central 100 x 100 px, NaN if none."""
    h, w = frame.depth_m.shape
    patch = frame.depth_m[h // 2 - 50:h // 2 + 50, w // 2 - 50:w // 2 + 50]
    valid = patch[patch > 0]
    return float(np.median(valid)) if valid.size else float("nan")


def draw(frame, lines):
    img = frame.color.copy()
    h, w = img.shape[:2]
    cv2.drawMarker(img, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 30, 1)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    args = parse_args()
    link = DryRunLink() if args.dry_run else TCPLink(host=args.host, port=args.tcp_port)

    idle_lines = ["1-6: +vx +vy +vz +wx +wy +wz   shift+1-6: negative",
                  "space: STOP   q: quit"]
    lines = idle_lines
    jog = None   # dict while a jog is running

    try:
        with RealSenseCamera() as cam:
            K = cam.get_intrinsics()
            while True:
                frame = cam.read()
                now = time.monotonic()

                if jog is not None:
                    if jog["phase"] == "move":
                        if now - jog["t0"] < args.duration:
                            # Resend every frame: the Pi stops after 0.3 s without a velocity
                            link.send_velocity(jog["result"])
                        else:
                            link.send_stop("jog done")
                            jog["phase"], jog["t1"] = "settle", now
                    elif jog["phase"] == "settle" and now - jog["t1"] >= args.settle:
                        motion = image_motion(jog["before"], frame.color)
                        name = f"{'+' if jog['sign'] > 0 else '-'}{jog['axis']}"
                        if motion is None:
                            report = f"{name}: not enough features to measure the motion"
                        else:
                            report = (f"{name}: dx {motion['dx']:+.1f} px  dy {motion['dy']:+.1f} px  "
                                      f"scale {motion['scale']:.3f}  rot {motion['rot']:+.2f} deg  "
                                      f"({motion['inliers']} inliers) -> {verdict(jog['axis'], jog['sign'], motion)}")
                        print(report + jog["expected_px"])
                        lines = [report, jog["expected_px"].strip()] + idle_lines
                        jog = None

                cv2.imshow(WINDOW, draw(frame, lines))
                key = cv2.waitKey(1) & 0xFF

                if key == ord(" "):
                    link.send_stop("jog test: space")
                    jog, lines = None, ["STOPPED"] + idle_lines
                elif key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                elif jog is None and (key in POSITIVE_KEYS or key in NEGATIVE_KEYS):
                    i = POSITIVE_KEYS.get(key, NEGATIVE_KEYS.get(key))
                    sign = 1 if key in POSITIVE_KEYS else -1
                    v = np.zeros(6)
                    v[i] = sign * (args.speed if i < 3 else args.wspeed)

                    # Rough expected image shift for x/y moves: f * distance / depth
                    z = center_depth(frame)
                    expected_px = ""
                    if AXES[i] in ("vx", "vy") and np.isfinite(z):
                        f = K.fx if AXES[i] == "vx" else K.fy
                        expected_px = f"  (expected about {f * args.speed * args.duration / z:.0f} px at depth {z:.2f} m)"

                    jog = {"axis": AXES[i], "sign": sign, "result": velocity_result(v), "before": frame.color.copy(),
                           "t0": now, "phase": "move", "expected_px": expected_px}
                    lines = [f"jogging {'+' if sign > 0 else '-'}{AXES[i]} = {v[i]:+.3f} for {args.duration:.1f} s"]
                    print(f"Jog {AXES[i]} {v[i]:+.3f} for {args.duration:.1f} s")
    finally:
        link.close()   # sends STOP
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
