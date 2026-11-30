"""Own one unmodified SONIC C++ child with live terminal log forwarding."""

from __future__ import annotations

import os
from pathlib import Path
import pty
import signal
import subprocess
import sys
import threading


class PolicyProcess:
    """Prewarm an unarmed child and observe its official runtime markers.

    The child receives a PTY on stdin because its keyboard reader uses tcgetattr.
    stdout/stderr are a pipe drained continuously to the parent's live terminal.
    ``send_start_key`` sends only ``]`` once per child, after initialization and
    a real planner/pose packet. The runner additionally requires an explicit
    headset PLAY event and validated tracking before publishing/sending ']'.
    Pauses terminate the child; subsequent prewarming never resumes control.
    """

    def __init__(self, repo, binary, *, log_stream=None, trace_directory=None):
        self.repo = Path(repo).resolve()
        self.binary = Path(binary).resolve()
        self.cwd = self.repo / "gear_sonic_deploy"
        self.command = [
            str(self.binary), "lo", "policy/sonic_v1_1/model_decoder.onnx", "reference/example/",
            "--obs-config", "policy/sonic_v1_1/observation_config.yaml",
            "--encoder-file", "policy/sonic_v1_1/model_encoder.onnx",
            "--planner-file", "planner/target_vel/V2/planner_sonic.onnx",
            "--input-type", "zmq_manager", "--zmq-host", "127.0.0.1",
            "--zmq-port", "5556", "--output-type", "zmq", "--disable-crc-check",
            "--sim-lockstep",
        ]
        self.ready = threading.Event()
        self.streaming = threading.Event()
        self.planner_mode = threading.Event()
        self.smpl_ready = threading.Event()
        self.controlling = threading.Event()
        self.pose_published = threading.Event()
        self.process = None
        self._master_fd = None
        self._reader_thread = None
        self._start_key_sent = False
        self._lock = threading.Lock()
        self._log_stream = log_stream
        self.generation = 0
        self.trace_directory = Path(trace_directory) if trace_directory is not None else None

    @property
    def started(self):
        return self.process is not None

    def start(self):
        """Spawn one fresh unarmed policy. No start key is sent here."""
        if self.process is not None and self.process.poll() is None:
            raise RuntimeError("SONIC policy is already running")
        self.stop()
        self.ready.clear()
        self.streaming.clear()
        self.smpl_ready.clear()
        self.controlling.clear()
        self.pose_published.clear()
        self._start_key_sent = False
        master_fd, slave_fd = pty.openpty()
        environment = os.environ.copy()
        # This diagnostic may only be enabled by this run's explicit CLI flag.
        environment.pop("SONIC_IO_TRACE_POLICY_FILE", None)
        if self.trace_directory is not None:
            environment["SONIC_IO_TRACE_POLICY_FILE"] = str(self.trace_directory / f"policy-{self.generation + 1:03d}.jsonl")
        try:
            process = subprocess.Popen(
                self.command, cwd=str(self.cwd), stdin=slave_fd,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", bufsize=1, start_new_session=True,
                env=environment,
            )
        except Exception:
            os.close(master_fd)
            raise
        finally:
            os.close(slave_fd)
        self.process = process
        self._master_fd = master_fd
        self.generation += 1
        self._reader_thread = threading.Thread(
            target=self._forward_logs, args=(process,),
            name=f"sonic-policy-logs-{self.generation}", daemon=True,
        )
        self._reader_thread.start()
        return process

    def _consume_line(self, line):
        """Markers verified in this repository's official C++ controller."""
        if line.strip() == "Init Done":
            self.ready.set()
        if "[ZMQManager] Initialized (default: PLANNER mode)" in line or "[ZMQManager] Switched to: PLANNER mode" in line:
            self.planner_mode.set()
            self.streaming.clear()
            self.smpl_ready.clear()
        elif "[ZMQManager] Switched to: STREAMED MOTION mode" in line:
            self.streaming.set()
            self.planner_mode.clear()
        elif "[ZMQManager] Switched to:" in line:
            self.streaming.clear()
            self.smpl_ready.clear()
        if line.strip() == "[SIM-SMPL] ready mode=2 joints=24 poses=21":
            self.smpl_ready.set()
        elif line.strip().startswith("[SIM-SMPL]"):
            self.smpl_ready.clear()
        if "operator_state.start=true, transitioning to CONTROL state" in line:
            self.controlling.set()

    def _forward_logs(self, process):
        stream = process.stdout
        try:
            for line in stream:
                if process is self.process:
                    self._consume_line(line)
                output = self._log_stream if self._log_stream is not None else sys.stdout
                try:
                    output.write(line)
                    output.flush()
                except (OSError, ValueError):
                    # Keep draining the pipe even if the user's terminal closes.
                    pass
        finally:
            stream.close()

    def mark_pose_published(self):
        """Caller invokes after actually publishing a valid pose for this child."""
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("Cannot mark a pose for an inactive SONIC child")
        self.pose_published.set()

    def send_start_key(self, *, planner=False):
        """Send only ']' once after the selected input path is ready."""
        with self._lock:
            if self._start_key_sent:
                return False
            if self.process is None or self.process.poll() is not None or self._master_fd is None:
                raise RuntimeError("SONIC child is not running")
            common = self.ready.is_set() and self.pose_published.is_set()
            mode_ready = self.planner_mode.is_set() if planner else self.streaming.is_set()
            if not (common and mode_ready):
                expected = (
                    "PLANNER and a published planner packet" if planner else
                    "STREAMED MOTION and a published pose"
                )
                raise RuntimeError(f"SONIC start needs Init Done, {expected}")
            written = os.write(self._master_fd, b"]")
            if written != 1:
                raise RuntimeError("Failed to send the SONIC start key")
            self._start_key_sent = True
            return True

    def poll(self):
        return None if self.process is None else self.process.poll()

    def stop(self):
        """Bounded termination of this child's own process group and PTY cleanup."""
        process = self.process
        if process is not None:
            for sig, timeout in ((signal.SIGINT, 3.0), (signal.SIGTERM, 2.0), (signal.SIGKILL, 1.0)):
                if process.poll() is not None:
                    break
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    process.wait(timeout=timeout)
                    break
                except subprocess.TimeoutExpired:
                    continue
            # A killed child should be reaped even if it exited between checks.
            if process.poll() is not None:
                process.wait()
        with self._lock:
            if self._master_fd is not None:
                try:
                    os.close(self._master_fd)
                except OSError:
                    pass
                self._master_fd = None
        if self._reader_thread is not None and self._reader_thread is not threading.current_thread():
            self._reader_thread.join(timeout=1.0)
            self._reader_thread = None
        self.ready.clear()
        self.streaming.clear()
        self.planner_mode.clear()
        self.smpl_ready.clear()
        self.controlling.clear()
        self.pose_published.clear()

    close = stop

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass
