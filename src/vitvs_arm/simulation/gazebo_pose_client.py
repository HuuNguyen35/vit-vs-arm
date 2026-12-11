"""
Isolated Gazebo pose-service client.

The worker process owns a Gazebo Transport Node used only for synchronous
/world/ibvs_world/set_pose requests. It does not subscribe to Gazebo topics.

The parent process communicates with the worker over stdin/stdout using
one JSON message per line.
"""

import json
import subprocess
import sys


MODEL_NAME = "ibvs_camera"
SET_POSE_SERVICE = "/world/ibvs_world/set_pose"


def _worker():
    """Run in a separate process. This process only sends pose requests."""
    from gz.transport13 import Node
    from gz.msgs10.pose_pb2 import Pose
    from gz.msgs10.boolean_pb2 import Boolean

    node = Node()

    # stdout is reserved for the parent/child protocol.
    print("READY", flush=True)

    for line in sys.stdin:
        try:
            command = json.loads(line)

            if command.get("command") == "quit":
                break

            position = command["position"]
            orientation = command["orientation"]

            request = Pose()
            request.name = MODEL_NAME

            request.position.x = float(position[0])
            request.position.y = float(position[1])
            request.position.z = float(position[2])

            request.orientation.x = float(orientation[0])
            request.orientation.y = float(orientation[1])
            request.orientation.z = float(orientation[2])
            request.orientation.w = float(orientation[3])

            transport_success, response = node.request(
                SET_POSE_SERVICE,
                request,
                Pose,
                Boolean,
                1000,
            )

            accepted = bool(response.data) if response is not None else False

            result = {
                "transport_success": bool(transport_success),
                "accepted": accepted,
            }

        except Exception as exc:
            result = {
                "transport_success": False,
                "accepted": False,
                "error": repr(exc),
            }

        print(json.dumps(result), flush=True)


class GazeboPoseClient:
    """Parent-side interface to the isolated Gazebo service process."""

    def __init__(self):
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "vitvs_arm.simulation.gazebo_pose_client",
                "--worker",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        startup = self.process.stdout.readline().strip()

        if startup != "READY":
            return_code = self.process.poll()

            self.close()

            raise RuntimeError(
                "Gazebo pose worker failed to start. "
                f"Startup output: {startup!r}; exit code: {return_code}"
            )

        print("[POSE CLIENT] Separate Gazebo service process ready.")

    def set_pose(self, position, orientation):
        """Request a model pose update and return (transport_success, accepted)."""

        if self.process.poll() is not None:
            raise RuntimeError(
                f"Gazebo pose worker exited with code {self.process.returncode}."
            )

        command = {
            "position": [float(v) for v in position],
            "orientation": [float(v) for v in orientation],
        }

        self.process.stdin.write(json.dumps(command, allow_nan=False) + "\n")
        self.process.stdin.flush()

        response_line = self.process.stdout.readline()

        if not response_line:
            raise RuntimeError(
                "Gazebo pose worker closed its output unexpectedly. "
                f"Exit code: {self.process.poll()}"
            )

        result = json.loads(response_line)

        if "error" in result:
            raise RuntimeError(
                f"Gazebo pose worker error: {result['error']}"
            )

        return (
            result["transport_success"],
            result["accepted"],
        )

    def close(self):
        """Ask the worker to exit and clean it up."""
        if not hasattr(self, "process") or self.process.poll() is not None:
            return

        try:
            self.process.stdin.write('{"command":"quit"}\n')
            self.process.stdin.flush()
            self.process.wait(timeout=2)
        except Exception:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        finally:
            if self.process.stdin:
                self.process.stdin.close()
            if self.process.stdout:
                self.process.stdout.close()


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker()
