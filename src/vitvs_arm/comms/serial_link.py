"""
Laptop -> Raspberry Pi 5 velocity link.

DINOv2 and the pipeline run on the laptop; the Pi (Alex) drives the arm.
Transport: USB serial cable (details to agree with Alex).

DRAFT message format, to confirm with Alex. One JSON object per line,
UTF-8, terminated by '\\n':

    laptop -> Pi  {"type": "vel", "seq": 812, "t": 1733.412, "status": "OK",
                   "v": [vx, vy, vz, wx, wy, wz], "reason": ""}
                  status: OK | STOP | CONVERGED
                  STOP and CONVERGED always carry v = [0, 0, 0, 0, 0, 0]
    laptop -> Pi  {"type": "rotate", "seq": 3, "t": ..., "angle_deg": 90}
    Pi -> laptop  {"type": "rotate_done", "seq": 3}

    v: camera optical frame (x right, y down, z forward), m/s and rad/s.
    rotate: turn the camera about its optical axis (+z) by angle_deg,
            right-hand rule (positive = clockwise seen from behind the camera).

Proposed rules for the Pi side: stop if no message for 0.3 s, stop on STOP
or CONVERGED, ignore lines that do not parse.
"""

import json
import time

STATUS_OK = "OK"
STATUS_STOP = "STOP"
STATUS_CONVERGED = "CONVERGED"

ZERO_V = [0.0] * 6


def velocity_message(seq, result):
    """Build the 'vel' message for a pipeline StepResult."""
    if result.converged:
        status, v = STATUS_CONVERGED, ZERO_V
    elif result.valid:
        status, v = STATUS_OK, [float(x) for x in result.v.flatten().tolist()]
    else:
        status, v = STATUS_STOP, ZERO_V

    return {
        "type": "vel",
        "seq": seq,
        "t": time.time(),
        "status": status,
        "v": v,
        "reason": result.reason,
    }


def stop_message(seq, reason):
    return {"type": "vel", "seq": seq, "t": time.time(), "status": STATUS_STOP,
            "v": ZERO_V, "reason": reason}


def rotate_message(seq, angle_deg):
    return {"type": "rotate", "seq": seq, "t": time.time(), "angle_deg": int(angle_deg)}


class DryRunLink:
    """
    Same interface as the serial link, but prints each message instead of
    sending it. Rotation completion is confirmed by hand (key press in run.py).
    """

    needs_manual_confirm = True

    def __init__(self, print_velocity=True):
        self._seq = 0
        self.print_velocity = print_velocity

    def _next_seq(self):
        self._seq += 1
        return self._seq

    def _emit(self, msg, show=True):
        line = json.dumps(msg)
        if show:
            print(f"[dry-run] -> {line}")
        return line

    def send_velocity(self, result):
        msg = velocity_message(self._next_seq(), result)
        # Always show STOP / CONVERGED; OK lines only if print_velocity
        return self._emit(msg, show=self.print_velocity or msg["status"] != STATUS_OK)

    def send_stop(self, reason):
        return self._emit(stop_message(self._next_seq(), reason))

    def send_rotate(self, angle_deg):
        seq = self._next_seq()
        self._emit(rotate_message(seq, angle_deg))
        return seq

    def wait_rotate_done(self, seq, timeout_s):
        raise RuntimeError("Dry run: confirm the rotation by hand (needs_manual_confirm)")

    def close(self):
        self.send_stop("shutdown")


class SerialLink:
    """
    Placeholder for the USB serial link to Alex's Raspberry Pi 5.
    To be filled in once the transport and format are agreed with Alex
    (will need pyserial).
    """

    needs_manual_confirm = False

    def __init__(self, port, baud=115200):
        raise NotImplementedError(
            "Serial link to the Pi is not implemented yet: agree the format with Alex. "
            "Use --dry-run for now."
        )

    def send_velocity(self, result):
        raise NotImplementedError

    def send_stop(self, reason):
        raise NotImplementedError

    def send_rotate(self, angle_deg):
        raise NotImplementedError

    def wait_rotate_done(self, seq, timeout_s):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError
