"""
TCP client for the Windows laptop.

Preserves the existing JSON-lines protocol and SerialLink-style API:
    send_velocity(result)
    send_stop(reason)
    send_rotate(angle_deg) -> seq
    poll_rotate_done(seq) -> bool
    close()

The Pi runs TCPServer and listens on 0.0.0.0:5000 by default.
"""

from __future__ import annotations

from collections import deque
import json
import math
import select
import socket
import time
from typing import Any


def _encode_message(message: dict[str, Any]) -> bytes:
    return (
        json.dumps(message, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def velocity_message(seq: int, result: Any) -> dict[str, Any]:
    """Convert the existing IBVS result object into the agreed wire format."""
    if bool(result.converged):
        status = "CONVERGED"
        velocity = [0.0] * 6
    elif bool(result.valid):
        status = "OK"
        velocity = [float(x) for x in result.v.flatten().tolist()]
        if len(velocity) != 6 or not all(math.isfinite(x) for x in velocity):
            raise ValueError("IBVS result.v must contain six finite values")
    else:
        status = "STOP"
        velocity = [0.0] * 6

    return {
        "type": "vel",
        "seq": seq,
        "t": time.time(),
        "status": status,
        "v": velocity,
        "reason": str(getattr(result, "reason", "") or ""),
    }


def stop_message(seq: int, reason: str = "") -> dict[str, Any]:
    return {
        "type": "vel",
        "seq": seq,
        "t": time.time(),
        "status": "STOP",
        "v": [0.0] * 6,
        "reason": str(reason),
    }

def teleop_message(seq: int, joint: int, delta_deg: float) -> dict[str, Any]:
    delta = float(delta_deg)
    if not math.isfinite(delta):
        raise ValueError("Teleop delta must be finite")
    joint = int(joint)
    if not 0 <= joint <= 4:
        raise ValueError("Teleop joint must be 0-4")
    return {
        "type": "teleop",
        "seq": seq,
        "t": time.time(),
        "joint": joint,
        "delta_deg": delta,
    }

def rotate_message(seq: int, angle_deg: float) -> dict[str, Any]:
    angle = float(angle_deg)
    if not math.isfinite(angle):
        raise ValueError("Rotation angle must be finite")
    return {
        "type": "rotate",
        "seq": seq,
        "t": time.time(),
        "angle_deg": angle,
    }


class TCPLink:
    """Laptop-side TCP client. One instance owns one TCP connection."""

    needs_manual_confirm = False

    def __init__(
        self,
        host: str,
        port: int = 5000,
        connect_timeout: float = 5.0,
        socket_timeout: float = 0.5,
        max_line_bytes: int = 4096,
    ):
        self.host = host
        self.port = int(port)
        self.max_line_bytes = int(max_line_bytes)
        self._seq = 0
        self._rx_buffer = bytearray()
        self._pending_messages: deque[dict[str, Any]] = deque()
        self._closed = False

        print(f"[TCP] Connecting to Raspberry Pi at {self.host}:{self.port}...")
        sock = socket.create_connection(
            (self.host, self.port), timeout=connect_timeout
        )
        sock.settimeout(socket_timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.socket = sock
        print("[TCP] Connected.")

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _send_message(self, message: dict[str, Any]) -> None:
        if self._closed:
            raise ConnectionError("TCP link is closed")
        try:
            self.socket.sendall(_encode_message(message))
        except (OSError, TimeoutError) as exc:
            raise ConnectionError(f"TCP send failed: {exc}") from exc

    def send_velocity(self, result: Any) -> None:
        self._send_message(velocity_message(self._next_seq(), result))

    def send_stop(self, reason: str = "STOP requested") -> None:
        self._send_message(stop_message(self._next_seq(), reason))

    def send_rotate(self, angle_deg: float) -> int:
        seq = self._next_seq()
        self._send_message(rotate_message(seq, angle_deg))
        return seq

    def send_teleop(self, joint: int, delta_deg: float) -> None:
        self._send_message(teleop_message(self._next_seq(), joint, delta_deg))

    def _receive_available(self) -> None:
        if self._closed:
            return

        while True:
            try:
                readable, _, _ = select.select([self.socket], [], [], 0)
                if not readable:
                    break
                chunk = self.socket.recv(4096)
            except (OSError, TimeoutError) as exc:
                raise ConnectionError(f"TCP receive failed: {exc}") from exc

            if not chunk:
                self._closed = True
                raise ConnectionError("Raspberry Pi closed the TCP connection")

            self._rx_buffer.extend(chunk)

            if (
                len(self._rx_buffer) > self.max_line_bytes
                and b"\n" not in self._rx_buffer
            ):
                self._rx_buffer.clear()
                continue

            while b"\n" in self._rx_buffer:
                raw, _, remainder = self._rx_buffer.partition(b"\n")
                self._rx_buffer = bytearray(remainder)
                if not raw or len(raw) > self.max_line_bytes:
                    continue
                try:
                    message = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(message, dict):
                    self._pending_messages.append(message)

    def poll_rotate_done(self, seq: int) -> bool:
        """Nonblocking check; retain unrelated Pi responses for later polling."""
        self._receive_available()
        found = False
        retained: deque[dict[str, Any]] = deque()

        while self._pending_messages:
            message = self._pending_messages.popleft()
            if (
                message.get("type") == "rotate_done"
                and message.get("seq") == seq
            ):
                found = True
            else:
                retained.append(message)

        self._pending_messages = retained
        return found

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.send_stop("Laptop communication link closing")
        except Exception:
            pass
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.socket.close()
        finally:
            self._closed = True
            print("[TCP] Connection closed.")
