"""GSB 10,8-2-LI surrogate, SI units. Shared by T2 and the URDF adapters."""
import math
from dataclasses import dataclass

STROKE = TRIGGER_STROKE_M = .0055
DEADBAND = .00045
DIRECTION_DEADBAND_M = .0008
GEAR_MIDPOINT_M = .002
NO_LOAD_RPM = {1: 380., 2: 1300.}
# Joint test ratings. Neither number is a measured stall curve or clutch setting.
RATED_NM = {"soft": 15., "hard": 30.}
ARMATURE = .0005  # effective rotor/gear inertia, numerical estimate, kg m²

def speed(press, gear=1):
    fraction = min(1., max(0., (float(press) - DEADBAND) / (STROKE - DEADBAND)))
    return fraction * NO_LOAD_RPM[gear] * math.tau / 60.

def drive(gear=1, profile="soft"):
    """Return velocity gain and effort cap. Estimate high gear at equal power."""
    cap = RATED_NM[profile] * NO_LOAD_RPM[1] / NO_LOAD_RPM[gear]
    return cap / speed(STROKE, gear), cap

@dataclass(frozen=True)
class DrillCommand:
    spindle_rad_s: float
    trigger_return_n: float
    spindle_damping: float
    spindle_limit_nm: float

def drill_command(trigger_m, trigger_velocity_m_s, direction_m, gear_m, profile="soft"):
    direction = int(direction_m > DIRECTION_DEADBAND_M) - int(direction_m < -DIRECTION_DEADBAND_M)
    gear = 2 if gear_m >= GEAR_MIDPOINT_M else 1
    stroke = min(STROKE, max(0., trigger_m))
    spring = max(-4., min(4., -520. * stroke - .7 * trigger_velocity_m_s))
    return DrillCommand(direction * speed(stroke, gear), spring, *drive(gear, profile))
