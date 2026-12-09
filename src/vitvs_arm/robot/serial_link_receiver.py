
import json
import serial


class SerialReceiver:
    """
    USB serial receiver for communication with the laptop.

    Laptop -> Pi:
        vel
        rotate

    Pi -> Laptop:
        rotate_done

    One JSON object per line, UTF-8, terminated by '\\n'.
    """

    def __init__(self, port="/dev/ttyACM0", baud=115200):
        self.serial = serial.Serial(
            port=port,
            baudrate=baud,
            timeout=0
        )

        self._rx_buffer = bytearray()

    def read_messages(self):
        """
        Read and parse all currently available messages.

        Returns:
            List of decoded JSON dictionaries.
        """

        waiting = self.serial.in_waiting

        if waiting:
            self._rx_buffer.extend(self.serial.read(waiting))

        messages = []

        while b"\n" in self._rx_buffer:
            line, _, remainder = self._rx_buffer.partition(b"\n")
            self._rx_buffer = bytearray(remainder)

            try:
                msg = json.loads(line.decode("utf-8").strip())
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            if isinstance(msg, dict):
                messages.append(msg)

        return messages

    def send_rotate_done(self, seq):
        """Tell the laptop that a rotation request has completed."""

        msg = {
            "type": "rotate_done",
            "seq": seq
        }

        line = json.dumps(msg) + "\n"
        self.serial.write(line.encode("utf-8"))
        self.serial.flush()

    def close(self):
        """Close the serial connection."""

        if self.serial.is_open:
            self.serial.close()


if __name__ == "__main__":

    receiver = SerialReceiver(
        port="/dev/ttyACM0",
        baud=115200
    )

    print("Serial receiver started. Waiting for laptop...")

    try:
        while True:

            messages = receiver.read_messages()

            for msg in messages:

                msg_type = msg.get("type")

                if msg_type == "vel":

                    seq = msg.get("seq")
                    status = msg.get("status")
                    velocity = msg.get("v")
                    reason = msg.get("reason", "")

                    print(f"\n[VELOCITY] seq={seq}")
                    print(f"Status:   {status}")
                    print(f"Velocity: {velocity}")
                    print(f"Reason:   {reason}")

                elif msg_type == "rotate":

                    seq = msg.get("seq")
                    angle = msg.get("angle_deg")

                    print(f"\n[ROTATE] seq={seq}, angle={angle} degrees")

                    # Temporary test behavior:
                    # Immediately acknowledge the rotation.
                    # Replace this with the actual motor movement later.
                    receiver.send_rotate_done(seq)

                else:
                    print(f"\n[UNKNOWN MESSAGE] {msg}")

    except KeyboardInterrupt:
        print("\nShutting down...")

    finally:
        receiver.close()
