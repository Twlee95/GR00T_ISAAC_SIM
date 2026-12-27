"""Inspire FTP (RH56DFTP) hand commands over DDS, same topics and type as the Inspire SDK bridge.

Topics rt/inspire_hand/ctrl/l and /r, type inspire::inspire_hand_ctrl (inspire_hand_sdk IDL).
angle_set order: little, ring, middle, index, thumb bend, thumb rotation; int16, 1000 = open, 0 = closed
(unitreerobotics/xr_teleoperate robot_hand_inspire.py). mode 0b0001 = angle control.

Joint angles use the URDF limits below linearly: 1000 = lower limit, 0 = upper limit. The real hand's
angle <-> 0..1000 curve has not been calibrated against these limits.

SONIC_INSPIRE_TRANSPORT=dds enables it (T1 and T2). SONIC_INSPIRE_DDS_DOMAIN (0), SONIC_INSPIRE_DDS_IFACE (lo).
"""

import os
from dataclasses import dataclass

import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotate
import cyclonedds.idl.types as types

TOPICS = {"left": "rt/inspire_hand/ctrl/l", "right": "rt/inspire_hand/ctrl/r"}
DOMAIN = int(os.environ.get("SONIC_INSPIRE_DDS_DOMAIN", "0"))
IFACE = os.environ.get("SONIC_INSPIRE_DDS_IFACE", "lo")
# Our order: thumb_1 (rotation), thumb_2 (bend), index_1, middle_1, ring_1, little_1
UPPER = (1.6581, 0.5864, 1.4381, 1.4381, 1.4381, 1.4381)  # rad, lower limits are 0
MODE_ANGLE = 0b0001


@dataclass
@annotate.final
@annotate.autoid("sequential")
class inspire_hand_ctrl(idl.IdlStruct, typename="inspire.inspire_hand_ctrl"):
    pos_set: types.sequence[types.int16, 6]
    angle_set: types.sequence[types.int16, 6]
    force_set: types.sequence[types.int16, 6]
    speed_set: types.sequence[types.int16, 6]
    mode: types.int8


def enabled():
    value = os.environ.get("SONIC_INSPIRE_TRANSPORT", "zmq").strip().lower()
    if value not in ("zmq", "dds"):
        raise ValueError("SONIC_INSPIRE_TRANSPORT must be zmq or dds")
    return value == "dds"


def to_angle_set(q):
    """6 joint angles (rad, our order) -> Inspire angle_set."""
    units = [int(round(1000.0 * (1.0 - min(1.0, max(0.0, float(v) / u))))) for v, u in zip(q, UPPER)]
    return units[::-1]


def from_angle_set(angle_set):
    """Inspire angle_set -> 6 joint angles (rad, our order)."""
    return [(1.0 - min(1000, max(0, int(a))) / 1000.0) * u for a, u in zip(list(angle_set)[::-1], UPPER)]


def _participant():
    from cyclonedds.core import DDSException
    from cyclonedds.domain import Domain, DomainParticipant

    config = ('<CycloneDDS><Domain Id="any"><General><Interfaces><NetworkInterface name="' + IFACE
              + '" priority="default" multicast="default"/></Interfaces></General></Domain></CycloneDDS>')
    domain = None
    try:
        domain = Domain(DOMAIN, config)
    except DDSException:
        # T2: the body DDS bridge already created this domain in the process; share it.
        print(f"[INSPIRE-DDS] domain {DOMAIN} already configured in this process; reusing its interface", flush=True)
    return domain, DomainParticipant(DOMAIN)


class InspireDDSPublisher:
    def __init__(self):
        from cyclonedds.pub import DataWriter
        from cyclonedds.topic import Topic

        self._domain, self._participant = _participant()
        self._writers = {side: DataWriter(self._participant, Topic(self._participant, name, inspire_hand_ctrl))
                         for side, name in TOPICS.items()}
        print(f"[INSPIRE-DDS] publishing {', '.join(TOPICS.values())} (domain {DOMAIN}, iface {IFACE})", flush=True)

    def send(self, message):
        """message: {"left": [6 rad], "right": [6 rad]}; a side without a new sample is not published."""
        for side, writer in self._writers.items():
            if side in message:
                writer.write(inspire_hand_ctrl(pos_set=[0] * 6, angle_set=to_angle_set(message[side]),
                                               force_set=[0] * 6, speed_set=[0] * 6, mode=MODE_ANGLE))

    def close(self):
        self._writers.clear()


class InspireDDSReader:
    """Non-blocking latest-sample reader (keep-last 1, no listener thread)."""

    def __init__(self):
        from cyclonedds.core import Policy, Qos
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic

        self._domain, self._participant = _participant()
        qos = Qos(Policy.History.KeepLast(1))
        self._readers = {side: DataReader(self._participant, Topic(self._participant, name, inspire_hand_ctrl), qos)
                         for side, name in TOPICS.items()}
        print(f"[INSPIRE-DDS] subscribed to {', '.join(TOPICS.values())} (domain {DOMAIN}, iface {IFACE})", flush=True)

    def poll(self):
        """{side: (6 rad, sender wall time s)} for sides with a new angle command."""
        result = {}
        for side, reader in self._readers.items():
            for sample in reader.take(1):
                angles = getattr(sample, "angle_set", None)  # None: InvalidSample (writer gone)
                if angles is not None and sample.mode & MODE_ANGLE and len(angles) == 6:
                    result[side] = (from_angle_set(angles), sample.sample_info.source_timestamp * 1e-9)
        return result

    def close(self):
        self._readers.clear()
