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
# import serial as pyserial
from collections import deque

STATUS_OK = "OK"
STATUS_STOP = "STOP"
STATUS_CONVERGED = "CONVERGED"

ZERO_V = [0.0] * 6


def velocity_message(seq, result):
    """Build the 'vel' message for a pipeline StepResult.

    Args:
        seq: Message sequence number.
        result: StepResult; converged gives CONVERGED, valid gives OK, else STOP.

    Returns:
        Message dict; v is zero for STOP and CONVERGED.
    """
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
    """Build a STOP 'vel' message with zero velocity and the given reason."""
    return {"type": "vel", "seq": seq, "t": time.time(), "status": STATUS_STOP,
            "v": ZERO_V, "reason": reason}


def rotate_message(seq, angle_deg):
    """Build a 'rotate' request; angle_deg is about the optical axis (+z), in degrees."""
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
        """Print (or hide, if quiet) the velocity message; returns the JSON line."""
        msg = velocity_message(self._next_seq(), result)
        # Always show STOP / CONVERGED; OK lines only if print_velocity
        return self._emit(msg, show=self.print_velocity or msg["status"] != STATUS_OK)

    def send_stop(self, reason):
        """Print a STOP message; returns the JSON line."""
        return self._emit(stop_message(self._next_seq(), reason))

    def send_rotate(self, angle_deg):
        """Print a rotate request; returns its seq for poll_rotate_done."""
        seq = self._next_seq()
        self._emit(rotate_message(seq, angle_deg))
        return seq

    def send_teleop(self, joint, delta_deg):
        print(f"[teleop] joint {joint} {delta_deg:+.1f} deg")

    def poll_rotate_done(self, seq):
        """Not usable in a dry run; the user confirms the rotation by hand."""
        raise RuntimeError("Dry run: confirm the rotation by hand (needs_manual_confirm)")

    def close(self):
        """Send a final STOP."""
        self.send_stop("shutdown")


# class SerialLink:
#     """
#     Placeholder for the USB serial link to Alex's Raspberry Pi 5.

#     Same interface as DryRunLink. Every method raises NotImplementedError until
#     the transport and format are agreed with Alex (will need pyserial).

#     Args:
#         port: Serial port name, e.g. "COM5".
#         baud: Baud rate.
#     """

#     needs_manual_confirm = False

#     def __init__(self, port, baud=115200):
#         raise NotImplementedError(
#             "Serial link to the Pi is not implemented yet: agree the format with Alex. "
#             "Use --dry-run for now."
#         )

#     def send_velocity(self, result):
#         raise NotImplementedError

#     def send_stop(self, reason):
#         raise NotImplementedError

#     def send_rotate(self, angle_deg):
#         raise NotImplementedError

#     def poll_rotate_done(self, seq):
#         """Return True once 'rotate_done' for seq has arrived.

#         Non-blocking: run.py calls it every frame, so it must return immediately.
#         """
#         raise NotImplementedError

#     def close(self):
#         raise NotImplementedError


class SerialLink:
    """
    USB serial link from laptop to Raspberry Pi.

    Uses the exact same message-building functions as DryRunLink:
        velocity_message()
        stop_message()
        rotate_message()

    Protocol:
        Laptop -> Pi: vel, rotate
        Pi -> Laptop: rotate_done

    One JSON object per line, UTF-8, terminated by '\\n'.
    """

    needs_manual_confirm = False

    def __init__(self, port, baud=115200):
        self.serial = pyserial.Serial(
            port=port,
            baudrate=baud,
            timeout=0,          # Non-blocking reads
            write_timeout=1
        )

        self._seq = 0
        self._rx_buffer = bytearray()
        self._pending_messages = deque()

    def _next_seq(self):
        self._seq += 1
        return self._seq

    def _send(self, msg):
        """Serialize and send one JSON message."""
        line = json.dumps(msg) + "\n"
        self.serial.write(line.encode("utf-8"))

    def send_velocity(self, result):
        """Send a velocity, STOP, or CONVERGED message."""
        msg = velocity_message(self._next_seq(), result)
        self._send(msg)

    def send_stop(self, reason):
        """Send an explicit STOP message."""
        msg = stop_message(self._next_seq(), reason)
        self._send(msg)

    def send_rotate(self, angle_deg):
        """Request camera rotation and return its sequence number."""
        seq = self._next_seq()
        msg = rotate_message(seq, angle_deg)
        self._send(msg)
        return seq

    def _read_messages(self):
        """
        Read all currently available serial data.

        Handles:
            - Partial messages
            - Multiple messages arriving together
            - Invalid JSON lines
        """

        waiting = self.serial.in_waiting

        if waiting:
            self._rx_buffer.extend(self.serial.read(waiting))

        while b"\n" in self._rx_buffer:
            line, _, remainder = self._rx_buffer.partition(b"\n")
            self._rx_buffer = bytearray(remainder)

            try:
                msg = json.loads(line.decode("utf-8").strip())
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            if isinstance(msg, dict):
                self._pending_messages.append(msg)

    def poll_rotate_done(self, seq):
        """
        Non-blocking check for a matching rotate_done response.

        Returns:
            True if the Pi has completed the requested rotation.
            False otherwise.
        """

        self._read_messages()

        # Check previously received messages.
        # Keep unrelated messages in the queue.
        for _ in range(len(self._pending_messages)):
            msg = self._pending_messages.popleft()

            if (
                msg.get("type") == "rotate_done"
                and msg.get("seq") == seq
            ):
                return True

            self._pending_messages.append(msg)

        return False

    def close(self):
        """Send a final STOP and close the serial connection."""

        if not self.serial.is_open:
            return

        try:
            self.send_stop("shutdown")
            self.serial.flush()
        finally:
            self.serial.close()