"""
Nonblocking TCP server for the Raspberry Pi robot controller.

Drop-in transport interface for the existing RobotController:
    read_messages() -> list[dict]
    send_rotate_done(seq)
    close()

The server listens for one laptop client. The control loop never waits for
a client to connect or for incoming bytes. A disconnected laptop can reconnect.
"""

from __future__ import annotations

import json
import socket
from typing import Any


class TCPServer:
    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 5000,
        max_line_bytes: int = 4096,
    ):
        self.host = host
        self.port = int(port)
        self.max_line_bytes = int(max_line_bytes)
        self._rx_buffer = bytearray()
        self._tx_queue = bytearray()
        self.client: socket.socket | None = None
        self._closed = False

        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((self.host, self.port))
        self.server.listen(1)
        self.server.setblocking(False)

        actual_port = self.server.getsockname()[1]
        print(f"[TCP] Listening on {self.host}:{actual_port}")
        print("[TCP] Waiting for laptop connection...")

    def _drop_client(self, reason: str = "") -> None:
        if self.client is not None:
            try:
                self.client.close()
            except OSError:
                pass
            self.client = None
        self._rx_buffer.clear()
        self._tx_queue.clear()
        if reason:
            print(f"[TCP] Client disconnected: {reason}")

    def _accept_client(self) -> None:
        if self.client is not None or self._closed:
            return
        try:
            client, address = self.server.accept()
        except BlockingIOError:
            return
        except OSError as exc:
            if not self._closed:
                print(f"[TCP] Accept error: {exc}")
            return

        client.setblocking(False)
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.client = client
        self._rx_buffer.clear()
        self._tx_queue.clear()
        print(f"[TCP] Laptop connected from {address[0]}:{address[1]}")

    def _flush_outgoing(self) -> None:
        if self.client is None or not self._tx_queue:
            return
        try:
            sent = self.client.send(self._tx_queue)
            if sent:
                del self._tx_queue[:sent]
        except BlockingIOError:
            pass
        except OSError as exc:
            self._drop_client(str(exc))

    def read_messages(self) -> list[dict[str, Any]]:
        """Accept if needed, then return all complete JSON objects available now."""
        self._accept_client()
        if self.client is None:
            return []

        messages: list[dict[str, Any]] = []

        while True:
            try:
                chunk = self.client.recv(4096)
            except BlockingIOError:
                break
            except OSError as exc:
                self._drop_client(str(exc))
                return messages

            if not chunk:
                self._drop_client("peer closed socket")
                return messages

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
                    messages.append(message)

        self._flush_outgoing()
        return messages

    def send_message(self, message: dict[str, Any]) -> None:
        """Queue a response for nonblocking transmission on the next loop pass."""
        if self._closed or self.client is None:
            return
        payload = (
            json.dumps(message, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode("utf-8")
        if len(self._tx_queue) + len(payload) > self.max_line_bytes * 4:
            self._drop_client("outgoing response queue exceeded limit")
            return
        self._tx_queue.extend(payload)
        self._flush_outgoing()

    def send_rotate_done(self, seq: int) -> None:
        self.send_message({"type": "rotate_done", "seq": int(seq)})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._drop_client()
        try:
            self.server.close()
        except OSError:
            pass
        print("[TCP] Server closed.")
