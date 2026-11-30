"""Record one local LeRobot v2.1 dataset per PICO Play/Reset demonstration."""
import argparse
import fcntl
from collections import deque
from bisect import bisect_left
import json
import shutil
from pathlib import Path
import queue
from threading import Thread
import subprocess
import tempfile
import time
from datetime import datetime, timezone

from concurrent.futures import ThreadPoolExecutor

import cv2
import imageio_ffmpeg
import pyarrow as pa
import pyarrow.parquet as pq
from gear_sonic.sonic_xr_pipeline.sonic_isaac.dds_bridge import (
    BODY_JOINT_NAMES, LEFT_HAND_JOINT_NAMES, RIGHT_HAND_JOINT_NAMES,
)
import msgpack
import numpy as np
import zmq

VIDEO = "observation.images.ego_view"
FPS = 30
SIGNAL = b"pot_record "
STATE = b"g1_debug"
JOINTS = list(BODY_JOINT_NAMES + LEFT_HAND_JOINT_NAMES + RIGHT_HAND_JOINT_NAMES)
FEATURES = {
    VIDEO: {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]},
    **{key: {"dtype": "float32", "shape": (43,), "names": JOINTS}
       for key in ("observation.state", "observation.velocity", "action")},
    **{key: {"dtype": "int64", "shape": (1,), "names": ["value"]}
       for key in ("camera_rx_ns", "state_rx_ns", "state_index")},
}

def robot_frame(payload):
    frame = {}
    for key, fields in {
        "observation.state": ("body_q", "left_hand_q", "right_hand_q"),
        "observation.velocity": ("body_dq", "left_hand_dq", "right_hand_dq"),
    }.items():
        parts = [np.asarray(payload[field], dtype=np.float32) for field in fields]
        if [x.shape for x in parts] != [(29,), (7,), (7,)]:
            raise ValueError(f"Unexpected G1 telemetry shape for {key}")
        vector = np.concatenate(parts)
        if not np.isfinite(vector).all():
            raise ValueError(f"Invalid telemetry for {key}")
        frame[key] = vector.tolist()
    if "recording_dds_ns" not in payload:
        raise RuntimeError("T3 is using the old telemetry binary. Rebuild the patched deploy target.")
    dds = list(map(int, payload["recording_dds_ns"]))
    action = np.asarray(payload["recording_target"], dtype=np.float32)
    if len(dds) != 3 or action.shape != (43,) or not np.isfinite(action).all():
        raise ValueError("Malformed current-cycle joint telemetry")
    frame.update(dds_ns=dds, target_ns=int(payload["recording_target_ns"]), action=action.tolist())
    frame["state_index"] = int(payload["index"])
    return frame

def camera_reader(process, events):
    """Calibrate the robot monotonic clock on the same bidirectional SSH connection."""
    try:
        pipe = process.stdout
        if pipe.readline(64) != b"READY\n":
            raise RuntimeError("Camera helper failed to start (see SSH/compiler output above)")
        probes = deque()
        sent = 0
        next_probe = 0
        def ping():
            nonlocal sent
            sent = time.monotonic_ns()
            process.stdin.write(b"?")
            process.stdin.flush()
        ping()
        while True:
            header = pipe.readline(160)
            if not header:
                raise EOFError("D435i stream ended")
            tag, *fields = header.split()
            now = time.monotonic_ns()
            if tag == b"P":
                remote, = map(int, fields)
                if not sent:
                    raise ValueError("Unmatched SSH clock reply")
                rtt = now - sent
                probes.append((now, rtt, (sent + now)//2 - remote))
                while len(probes) > 1 and now - probes[0][0] > 30_000_000_000:
                    probes.popleft()
                sent = 0
                next_probe = now + (0 if len(probes) < 8 else 1_000_000_000)
            elif tag == b"F":
                remote, seq, flags, size = map(int, fields)
                if not 0 < size < 4_000_000:
                    raise ValueError("Bad JPEG length")
                data = pipe.read(size)
                if len(data) != size:
                    raise EOFError("Truncated D435i JPEG")
                if probes:
                    anchor_end, rtt, offset = min(probes, key=lambda p: p[1])
                    meta = dict(remote_ns=remote, capture_ns=remote+offset, sequence=seq,
                                timestamp_source=flags, sync_rtt_ns=rtt, offset_ns=offset,
                                sync_host_ns=anchor_end-rtt//2, rx_ns=time.monotonic_ns())
                    events.put(("camera", meta["capture_ns"], (meta, data)))
            else:
                raise ValueError(f"Bad D435i stream header {header!r}")
            if not sent and now >= next_probe:
                ping()
    except Exception as exc:
        events.put(("camera_error", 0, exc))


def subscriber_reader(events):
    ctx = zmq.Context()
    sockets = {}
    try:
        poller = zmq.Poller()
        for port, topic in ((5556, SIGNAL), (5557, STATE)):
            sock = ctx.socket(zmq.SUB)
            sock.setsockopt(zmq.SUBSCRIBE, topic)
            sock.connect(f"tcp://127.0.0.1:{port}")
            poller.register(sock, zmq.POLLIN)
            sockets[sock] = topic
        while True:
            for sock, _ in poller.poll():
                topic = sockets[sock]
                raw = sock.recv()[len(topic):]
                received = time.monotonic_ns()
                if topic == SIGNAL:
                    events.put(("control", received, json.loads(raw)))
                else:
                    sample = robot_frame(msgpack.unpackb(raw, raw=False))
                    sample["state_rx_ns"] = received
                    events.put(("state", received, sample))
    except Exception as exc:
        events.put(("error", 0, exc))
    finally:
        for sock in sockets:
            sock.close(0)
        ctx.term()

def aligned_runs(frames, joints, origin, max_gap):
    """30 Hz training grid, aligned to the chosen image's actual capture time."""
    from bisect import bisect_left
    frames = sorted(frames, key=lambda f: f["capture_ns"])
    camera = [f["capture_ns"] for f in frames]
    groups = []
    for g in range(3):
        by_time = {}
        for j in joints:
            t = j["dds_ns"][g]
            if t > 0:
                by_time.setdefault(t, j)
        groups.append((sorted(by_time), by_time))
    commands = {j["target_ns"]: j for j in joints if j["target_ns"] > 0}
    cmd_time = sorted(commands)
    if not camera or not cmd_time or any(not times for times, _ in groups):
        return []
    runs = []
    run = None
    for grid in range(round((camera[-1]-origin)*FPS/1e9)+1):
        target = origin + round(grid*1e9/FPS)
        i = bisect_left(camera, target)
        near = min(range(max(0,i-1), min(len(camera),i+1)), key=lambda k: abs(camera[k]-target))
        tick = camera[near]
        cmd = bisect_left(cmd_time, tick)
        if abs(tick-target) > 0.55e9/FPS or cmd == len(cmd_time) or cmd_time[cmd]-tick > max_gap:
            run = None
            continue
        if cmd_time[cmd] != tick and (cmd == 0 or
                commands[cmd_time[cmd]]["state_index"] != commands[cmd_time[cmd-1]]["state_index"] + 1):
            # A dropped policy message may contain the actual next command.
            run = None
            continue
        row = {"observation.state": [], "observation.velocity": []}
        for (times, samples), (lo, hi) in zip(groups, ((0,29),(29,36),(36,43))):
            right = bisect_left(times, tick)
            if right == len(times):
                break
            end = times[right]
            begin = end if tick == end else times[right-1] if right else None
            if begin is None or end-begin > max_gap:
                break
            weight = (tick-begin)/(end-begin) if end != begin else 0
            for key in row:
                left = np.asarray(samples[begin][key][lo:hi])
                delta = np.asarray(samples[end][key][lo:hi]) - left
                row[key].extend(left + weight*delta)
        else:
            action = commands[cmd_time[cmd]]
            row.update(action=action["action"], state_index=action["state_index"],
                       state_rx_ns=action["state_rx_ns"], target_ns=cmd_time[cmd],
                       camera_rx_ns=frames[near]["rx_ns"], capture_ns=tick,
                       capture_time_s=(tick-origin)/1e9, grid_index=grid, source=frames[near])
            if run is None:
                run = []
                runs.append(run)
            run.append(row)
            continue
        run = None
    return runs


def merge_stats(episodes):
    merged = {}
    for key in episodes[0]:
        parts = [ep[key] for ep in episodes]
        counts = [v["count"][0] for v in parts]
        means = np.asarray([v["mean"] for v in parts])
        mean = np.average(means, axis=0, weights=counts)
        var = np.average([np.square(v["std"]) + np.square(m-mean) for v,m in zip(parts,means)],
                         axis=0, weights=counts)
        merged[key] = dict(mean=mean.tolist(), std=np.sqrt(var).tolist(),
                           min=np.min([v["min"] for v in parts],axis=0).tolist(),
                           max=np.max([v["max"] for v in parts],axis=0).tolist(), count=[sum(counts)])
    return merged


def export_episode(take, task, reset_ns, max_gap):
    directory = take.directory
    raw = directory / "raw"
    def read_rows(filename):
        with (raw / filename).open() as stream:
            return [json.loads(line) for line in stream]
    # Refit from the lowest round-trip probe per five-second window. Interpolate
    # offsets in remote time to handle drift without reordering across SSH jitter.
    from bisect import bisect_left
    captured = read_rows("camera.jsonl")
    anchors = {}
    for f in captured:
        remote = f["sync_host_ns"] - f["offset_ns"]
        bucket = remote//5_000_000_000
        candidate = (f["sync_rtt_ns"], remote, f["offset_ns"])
        anchors[bucket] = min(candidate,anchors.get(bucket,candidate))
    probes = sorted(anchors.values(),key=lambda a:a[1])
    remote_times = [a[1] for a in probes]
    frames = []
    for f in captured:
        t = f["remote_ns"]
        i = bisect_left(remote_times,t)
        left = probes[max(0,i-1)]
        right = probes[min(i,len(probes)-1)]
        off = left[2]
        if left[1] != right[1]:
            off += round((right[2]-left[2])*(t-left[1])/(right[1]-left[1]))
        f["capture_ns"] = t + off
        if take.start_ns <= f["capture_ns"] < reset_ns:
            frames.append(f)
    joints = read_rows("joints.jsonl")
    origin = min((f["capture_ns"] for f in frames), default=None)
    # Pre/post-roll joint samples may bracket a frame; action labels must belong to this take.
    for j in joints:
        if j["target_ns"] >= reset_ns:
            j["target_ns"] = 0
    runs = aligned_runs(frames, joints, origin, max_gap) if frames else []
    capture = dict(play_ns=take.start_ns, reset_ns=reset_ns, first_capture_ns=origin,
                   max_interpolation_gap_ns=max_gap, source_frames=len(frames),
                   camera_clock="V4L2 MONOTONIC mapped by SSH midpoint; source 0=EOF, 65536=SOE",
                   joint_clock="per-channel server DDS buffer update, CLOCK_MONOTONIC",
                   action="first current-cycle requested joint target issued at/after image",
                   raw_joints="includes boundary samples", source_time_column="capture_time_s",
                   training_grid_hz=FPS, calibration_rtt_remote_offset_ns=probes)
    (raw / "capture.json").write_text(json.dumps(capture, indent=2))
    if not runs:
        dest = directory.parent / take.name
        if dest.exists():
            raise FileExistsError(dest)
        directory.rename(dest)
        print(f"[POT] RAW ONLY: no aligned training interval; files at {dest}/raw", flush=True)
        return
    output = directory / "dataset"
    meta = output / "meta"
    meta.mkdir(parents=True)
    data_template = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    video_template = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    all_stats, episodes = [], []
    total = 0
    for episode, records in enumerate(runs):
        keys = dict(episode_chunk=episode//1000, episode_index=episode, video_key=VIDEO)
        stats, features = write_run(output/data_template.format(**keys), output/video_template.format(**keys),
                                    records, raw/"frames.mjpg", episode, total)
        all_stats.append(stats)
        episodes.append(dict(episode_index=episode,tasks=[task],length=len(records)))
        total += len(records)
    info = dict(codebase_version="v2.1", robot_type="unitree_g1_dex3", fps=FPS,
                total_episodes=len(runs), total_frames=total, total_tasks=1, total_videos=len(runs),
                total_chunks=(len(runs)+999)//1000, chunks_size=1000, splits={"train": f"0:{len(runs)}"},
                data_path=data_template, video_path=video_template, features=features)
    def groups(column):
        return {key: {"start": a, "end": b, "original_key": column}
                for key, a, b in (("body", 0, 29), ("left_hand", 29, 36), ("right_hand", 36, 43))}
    modality = {"state": groups("observation.state"), "action": groups("action"),
                "video": {"ego_view": {"original_key": VIDEO}},
                "annotation": {"human.task_description": {"original_key": "task_index"}}}
    for key, value in (("info", info), ("stats", merge_stats(all_stats)), ("modality",modality),
                       ("capture",capture)):
        (meta/f"{key}.json").write_text(json.dumps(value,allow_nan=False))
    for key, rows in (("episodes", episodes), ("tasks",[dict(task_index=0,task=task)]),
                      ("episodes_stats",[dict(episode_index=i,stats=v) for i,v in enumerate(all_stats)])):
        (meta/f"{key}.jsonl").write_text("".join(json.dumps(v,allow_nan=False)+"\n" for v in rows))
    dest = directory.parent/take.name
    if dest.exists():
        raise FileExistsError(dest)
    raw.rename(output/"raw")
    output.rename(dest)
    directory.rmdir()
    print(f"[POT] SAVED {total} training frames ({len(frames)} captured) -> {dest}", flush=True)


def write_run(parquet_path, video_path, records, source, episode, first_row):
    count = len(records)
    for path in (parquet_path, video_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f","mjpeg","-framerate",str(FPS),
               "-i","pipe:0","-an","-c:v","libx264","-threads","2","-pix_fmt","yuv420p","-crf","18",
               "-preset","veryfast","-movflags","+faststart",str(video_path)]
    with source.open("rb") as src, subprocess.Popen(command,stdin=subprocess.PIPE) as ff:
        for row in records:
            frame = row["source"]
            src.seek(frame["offset"])
            image = src.read(frame["size"])
            if len(image) != frame["size"]:
                raise ValueError("Truncated raw frame")
            ff.stdin.write(image)
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("FFmpeg failed")
    stats = {}
    features = {**FEATURES}
    columns = {}
    def add_column(key, values, dtype, vector=False):
        arr = np.asarray(values, dtype=dtype)
        if vector:
            cols = pa.FixedSizeListArray.from_arrays(pa.array(arr.reshape(-1)), arr.shape[1])
        else:
            cols = pa.array(arr)
            features[key] = {"dtype": dtype, "shape": [1], "names": None}
        columns[key] = cols
        numbers = arr.reshape(count, -1)
        stats[key] = {"min": numbers.min(0).tolist(), "max": numbers.max(0).tolist(),
                      "mean": numbers.mean(0).tolist(), "std": numbers.std(0).tolist(), "count": [count]}

    for key in ("observation.state", "observation.velocity", "action"):
        add_column(key, [row[key] for row in records], "float32", vector=True)
    for key in ("state_index", "state_rx_ns", "camera_rx_ns", "capture_ns", "target_ns", "grid_index"):
        add_column(key, [row[key] for row in records], "int64")
    indices = np.arange(count)
    add_column("frame_index", indices, "int64")
    add_column("timestamp", indices / FPS, "float32")
    add_column("capture_time_s", [r["capture_time_s"] for r in records], "float64")
    add_column("index", indices + first_row, "int64")
    add_column("episode_index", np.full(count, episode), "int64")
    add_column("task_index", np.zeros(count), "int64")
    pq.write_table(pa.table(columns), parquet_path, compression="zstd")

    # Decode the published MP4 and compute RGB statistics in [0,1].
    capture = cv2.VideoCapture(str(video_path))
    rgb_sum, rgb_sq = np.zeros(3), np.zeros(3)
    low, high = np.ones(3), np.zeros(3)
    nframes = npixels = 0
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            if bgr.shape != (480, 640, 3):
                raise ValueError(f"Invalid video frame size {bgr.shape}")
            rgb = bgr[::8, ::8, ::-1].reshape(-1, 3).astype(np.float64) / 255
            rgb_sum += rgb.sum(0)
            rgb_sq += np.square(rgb).sum(0)
            low, high = np.minimum(low, rgb.min(0)), np.maximum(high, rgb.max(0))
            npixels += len(rgb)
            nframes += 1
    finally:
        capture.release()
    if nframes != count or pq.ParquetFile(parquet_path).metadata.num_rows != count:
        raise ValueError("MP4 frame count and parquet row count must match")
    mean = rgb_sum / npixels
    std = np.sqrt(np.maximum(0, rgb_sq / npixels - mean ** 2))
    stats[VIDEO] = {key: data.reshape(3, 1, 1).tolist() for key, data in
                    (("mean", mean), ("std", std), ("min", low), ("max", high))}
    stats[VIDEO]["count"] = [count]
    features[VIDEO] = {**FEATURES[VIDEO], "info": {"video.fps": FPS, "video.width": 640,
                       "video.height": 480, "video.channels": 3, "video.codec": "h264",
                       "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "has_audio": False}}
    return stats, features

class Take:
    def __init__(self, root, start):
        self.start_ns = start
        self.name = datetime.now(timezone.utc).strftime("pot_%Y%m%dT%H%M%S_%fZ")
        self.directory = Path(tempfile.mkdtemp(prefix="."+self.name+"-",dir=root))
        raw = self.directory/"raw"
        raw.mkdir()
        self.joints = (raw/"joints.jsonl").open("w")
        self.frames = (raw/"camera.jsonl").open("w")
        self.video = (raw/"frames.mjpg").open("wb")
        self.reset = None
        self.deadline = None
        self.last_camera = self.last_joint = 0
        (raw/"play_ns.txt").write_text(str(start))

    def record(self, kind, tick, value):
        if kind == "state":
            self.joints.write(json.dumps(value, separators=(",",":"))+"\n")
            self.last_joint = min(value["dds_ns"])
        else:
            self.last_camera = tick
            if tick < self.start_ns - 500_000_000 or (self.reset is not None and tick > self.reset + 500_000_000):
                return
            meta, jpeg = value
            entry = dict(meta, offset=self.video.tell(), size=len(jpeg))
            self.video.write(jpeg)
            self.frames.write(json.dumps(entry)+"\n")

    def stop(self, reset):
        self.reset = reset
        self.deadline = time.monotonic() + 2
        (self.directory/"raw/reset_ns.txt").write_text(str(reset))

    def complete(self):
        return (min(self.last_joint,self.last_camera) >= self.reset or
                time.monotonic() >= self.deadline)

    def close(self):
        for stream in (self.video,self.frames,self.joints):
            stream.close()


def run(args):
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/".recorder.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_locked(root,args)


def run_locked(root,args):
    import base64
    device = "/dev/v4l/by-id/usb-Intel_R__RealSense_TM__Depth_Camera_435i_Intel_R__RealSense_TM__Depth_Camera_435i_260223061715-video-index0"
    code = base64.b64encode(Path(__file__).with_name("pot_v4l2.c").read_bytes()).decode("ascii")
    # Compile only in a private temporary directory on the camera computer.
    remote = ("set -e; dir=$(mktemp -d); trap 'rm -rf -- \"$dir\"' EXIT; "
              f"echo {code} | base64 -d > \"$dir/cam.c\"; "
              f'cc -O2 "$dir/cam.c" -ljpeg -o "$dir/cam"; "$dir/cam" {device}')
    events = queue.Queue(maxsize=256)
    joined_ns = time.monotonic_ns()
    max_gap = round(args.max_gap_ms*1e6)
    with ThreadPoolExecutor(max_workers=1) as exporter, subprocess.Popen(
            ["ssh","-T",args.robot,remote],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as camera:
        Thread(target=camera_reader,args=(camera,events),daemon=True).start()
        Thread(target=subscriber_reader,args=(events,),daemon=True).start()
        recent = deque(maxlen=512)
        active = None
        camera_failure = None
        closing = []
        pending = []
        seen = set()
        last_play = 0
        def finish(take):
            take.close()
            pending.append(exporter.submit(export_episode,take,args.task,take.reset,max_gap))
        print("[POT] Waiting for PICO, camera and current-cycle telemetry",flush=True)
        try:
            while True:
                pending = [job for job in pending if not check_done(job)]
                try:
                    kind,tick,value = events.get(timeout=.1)
                except queue.Empty:
                    kind = None
                if kind == "camera_error":
                    camera_failure = value
                    if not active and not closing:
                        raise value
                    print(f"[POT] Camera ended: {value}. Reset will save available frames.",flush=True)
                    kind = None
                if kind == "error":
                    raise value
                if kind and kind not in seen:
                    seen.add(kind)
                    print(f"[POT] {kind} connected",flush=True)
                if kind in ("state","camera"):
                    recent.append((kind,tick,value))
                    if active:
                        active.record(kind,tick,value)
                    for take in closing:
                        take.record(kind,tick,value)
                elif kind == "control":
                    play,reset = value
                    if active and reset >= active.start_ns:
                        active.stop(reset)
                        closing.append(active)
                        active = None
                        print("[POT] RESET: finalizing",flush=True)
                    if play != last_play and play >= joined_ns and play > reset and active is None and camera_failure is None:
                        active = Take(root,play)
                        print("[POT] RECORDING",flush=True)
                        for k,t,v in recent:
                            if k == "camera" or t >= play-max_gap:
                                active.record(k,t,v)
                    last_play = play
                for take in closing.copy():
                    if take.complete():
                        finish(take)
                        closing.remove(take)
                if camera_failure is not None and not active and not closing:
                    raise camera_failure
        finally:
            camera.terminate()
            if active:
                active.close()
                print(f"[POT] Interrupted before Reset: raw capture at {active.directory}/raw",flush=True)
            for take in closing:
                finish(take)
            for job in pending:
                try:
                    job.result()
                except Exception as exc:
                    print(f"[POT] SAVE FAILED: {exc}; raw capture retained",flush=True)


def check_done(job):
    if job.done():
        try:
            job.result()
        except Exception as exc:
            print(f"[POT] SAVE FAILED: {exc}; staging files retained", flush=True)
        return True
    return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--robot", default="unitree@192.168.123.164")
    parser.add_argument("--task", required=True)
    parser.add_argument("--max-gap-ms", type=float, default=100,
                        help="Only affects training export; raw streams are always retained")
    args = parser.parse_args()
    if not np.isfinite(args.max_gap_ms) or args.max_gap_ms <= 0:
        parser.error("--max-gap-ms must be positive and finite")
    try:
        run(args)
    except KeyboardInterrupt:
        pass
