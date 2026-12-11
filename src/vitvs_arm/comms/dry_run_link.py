"""Local logging for dry runs of the laptop controller."""

import json

from vitvs_arm.comms.tcp_link import rotate_message, stop_message, velocity_message


class DryRunLink:
    """Print robot commands locally and confirm rotation by hand."""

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
        return self._emit(msg, show=self.print_velocity or msg["status"] != "OK")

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
