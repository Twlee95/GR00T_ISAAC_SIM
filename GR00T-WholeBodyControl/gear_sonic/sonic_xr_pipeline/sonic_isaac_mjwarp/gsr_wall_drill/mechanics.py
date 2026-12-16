"""SI units. Local +X points from the robot into the wall."""
import math
import os
import numpy as np
if __package__:
    from . import gsb_motor as motor
else:
    import gsb_motor as motor

speed, STROKE, DEADBAND = motor.speed, motor.STROKE, motor.DEADBAND

AXIS = np.array([0.9999350063, 0.008999415057, -0.006999545044])
AXIS /= np.linalg.norm(AXIS)
SIDE = np.array([0., 1., 0.])
SIDE -= AXIS * AXIS[1]
SIDE /= np.linalg.norm(SIDE)
UP = np.cross(AXIS, SIDE)
BIT_FRAME = np.column_stack((AXIS, SIDE, UP))
TIP_LENGTH = .0965  # from the spindle pivot, follows the scanned exposed length
# SONIC_GSR_SCREW selects the screw (default m30). Same 15 mm travel and 25 mm under-head length.
# m6 : ISO 4762 M6 x 25 coarse, nominal 5 mm hex tool. Socket s limits 5.02-5.14 mm.
# m30: ISO 4762 M30 coarse: dk 45, k 30, s 22, t 15.5, P 3.5 mm (e.g. Westfield Fasteners ISO 4762
#      M30 technical summary). Socket modelled 22.08 mm (>= ISO s min); hex tool 21.76 mm, i.e. 0.32 mm
#      across-flats clearance (requested for easier training data; ISO 2936 22 mm key s 21.87-22.00, so the
#      tool is 0.11 mm under the key minimum; M30 socket s 22.065-22.275 -> standard range 0.065-0.405 mm). Thread friction unchanged (estimated).
SCREW = os.environ.get("SONIC_GSR_SCREW", "m30").strip().lower()
_SIZES = {
    "m6": dict(FLATS=.005, SOCKET_FLATS=.00508, DEPTH=.003, HEAD_DIAMETER=.010, HEAD_LENGTH=.006,
               THREAD_DIAMETER=.006, PITCH=.001),
    "m30": dict(FLATS=.02176, SOCKET_FLATS=.02208, DEPTH=.0155, HEAD_DIAMETER=.045, HEAD_LENGTH=.030,
                THREAD_DIAMETER=.030, PITCH=.0035),
}
if SCREW not in _SIZES:
    raise ValueError("SONIC_GSR_SCREW must be m6 or m30")
FLATS, SOCKET_FLATS, DEPTH, HEAD_DIAMETER, HEAD_LENGTH, THREAD_DIAMETER, PITCH = (
    _SIZES[SCREW][k] for k in ("FLATS", "SOCKET_FLATS", "DEPTH", "HEAD_DIAMETER", "HEAD_LENGTH",
                               "THREAD_DIAMETER", "PITCH"))
UNDER_HEAD_LENGTH = .025
HEX_CONTACT_OFFSET = .000015  # below half the nominal across-flats clearance
TRAVEL = .015
LEAD_PER_RAD = PITCH / math.tau
TURN_LIMIT = TRAVEL / LEAD_PER_RAD
# Turn friction floor 0.8 N m: above the largest torque one Inspire finger can put on the head rim,
# FORCE_SET 3000 g (29.4 N, RH56DFTP manual) x head radius 22.5 mm (ISO 4762 M30 dk 45) = 0.66 N m,
# so a grazing finger no longer turns the screw. Ceiling 2.8 N m stays far below the drill cap
# (gsb_motor gear 1 soft 15 N m). Was .040 / .040 (estimated) -> turned by light contact.
# Requested much higher turn torque: default 3x the 0.8 / 0.8 above -> 2.4 N m at the start, 5.76 N m at
# 14 mm, 8.4 N m at seating (drill cap gear 1 soft 15 N m). SONIC_GSR_THREAD_NM / SONIC_GSR_SEAT_NM override.
THREAD_FRICTION = float(os.environ.get("SONIC_GSR_THREAD_NM", "2.4"))  # N m at initial 10 mm engagement
# Seating peak fixed above the drill cap for every initial value T0: the torque at full insertion (15 mm)
# is END_NM = 16.8 N m (the earlier 4.8 / 4.8 curve, 1.12 x gsb_motor gear 1 soft cap 15 N m), so the
# drill always stalls at the head seat. Seat term = END_NM - 2.5 x T0 (over the last 1 mm, squared ramp).
# Success (seated(): 14.8 mm) needs 0.88 T0 + 0.64 END_NM < cap -> T0 < 4.83 N m with gear 1 soft.
# SONIC_GSR_SEAT_NM is no longer used (seat term is derived from END_NM).
END_NM = float(os.environ.get("SONIC_GSR_END_NM", "16.8"))
# SONIC_GSR_THREAD_NM_RANGE="lo,hi": T0 drawn uniformly per episode (reset); unset -> fixed THREAD_FRICTION.
_range = os.environ.get("SONIC_GSR_THREAD_NM_RANGE", "").strip()
THREAD_NM_RANGE = tuple(float(v) for v in _range.split(",")) if _range else None
if not (0. <= THREAD_FRICTION and math.isfinite(THREAD_FRICTION + END_NM) and END_NM > 0.):
    raise ValueError("SONIC_GSR_THREAD_NM / SONIC_GSR_END_NM must be finite, non-negative N m")
if THREAD_NM_RANGE is not None and not (len(THREAD_NM_RANGE) == 2 and 0. <= THREAD_NM_RANGE[0]
                                        <= THREAD_NM_RANGE[1] and math.isfinite(sum(THREAD_NM_RANGE))):
    raise ValueError("SONIC_GSR_THREAD_NM_RANGE must be 'lo,hi' with 0 <= lo <= hi (N m)")
# SONIC_GSR_THREAD_NM_LEVELS="a,b,c,...": T0 picked per episode from these fixed levels (e.g. 4 evenly spaced
# 2.4,3.2,4.0,4.8). The level with the fewest recorded episodes in this simulator process is picked
# (ties at random), so the levels stay balanced. Counts start at 0 each time T2 starts.
_levels = os.environ.get("SONIC_GSR_THREAD_NM_LEVELS", "").strip()
THREAD_NM_LEVELS = tuple(float(v) for v in _levels.split(",")) if _levels else None
if THREAD_NM_LEVELS is not None and not (THREAD_NM_LEVELS and all(0. <= v and math.isfinite(v)
                                                                  for v in THREAD_NM_LEVELS)):
    raise ValueError("SONIC_GSR_THREAD_NM_LEVELS must be 'a,b,...' finite, non-negative N m")
if THREAD_NM_LEVELS is not None and THREAD_NM_RANGE is not None:
    raise ValueError("Set SONIC_GSR_THREAD_NM_LEVELS or SONIC_GSR_THREAD_NM_RANGE, not both")
# SONIC_GSR_START_TURN_DEG="lo,hi": initial screw turn drawn uniformly per episode (reset), degrees.
# Insertion follows the screw equality (insertion = turn x LEAD_PER_RAD, offset 0): M30 P 3.5 mm ->
# 360 deg = 3.5 mm, 60 deg (hex symmetry) = 0.58 mm. Unset -> 0 (screw starts at 0 deg / 0 mm).
_start = os.environ.get("SONIC_GSR_START_TURN_DEG", "").strip()
START_TURN_DEG_RANGE = tuple(float(v) for v in _start.split(",")) if _start else None
if START_TURN_DEG_RANGE is not None and not (
        len(START_TURN_DEG_RANGE) == 2 and 0. <= START_TURN_DEG_RANGE[0] <= START_TURN_DEG_RANGE[1]
        and math.radians(START_TURN_DEG_RANGE[1]) * PITCH / math.tau < TRAVEL - .0002):
    raise ValueError("SONIC_GSR_START_TURN_DEG must be 'lo,hi' degrees, 0 <= lo <= hi, "
                     "start depth below the 14.8 mm success depth")
# Screw position grid. screw_m30.usdc has prismatic joints offset_y / offset_z (+-GRID_LIMIT) between the
# fixed base and the insertion joint (assets/make_screw_m30.py); the board has no pilot hole
# (assets/make_fixture_table.py solid_plank). SONIC_GSR_SCREW_GRID_M=pitch: 3 x 3 cells around the original
# screw position (centre + 8), pitch in m. The cell with the fewest recorded episodes in this simulator
# process is picked (ties at random). Unset -> centre only (offset 0).
GRID_LIMIT = .05  # m, joint range in screw_m30.usdc
# Lock stiffness: offline MuJoCo 3.12 test of the same chain (dt 5 ms, joint range [v, v], solref .010):
# 50 N on the head moves the lock 2.79 mm with armature 0, 0.13 mm with 10 kg, 0.013 mm with 100 kg.
GRID_ARMATURE = 100.  # kg, offset_y / offset_z dof armature (also newton:armature in screw_m30.usdc)
BOARD_HALF_HEIGHT = .09  # m, board z .89-1.07 around the screw z .98 (before WALL_RAISE), make_fixture_table.py
_grid = os.environ.get("SONIC_GSR_SCREW_GRID_M", "").strip()
SCREW_GRID_M = float(_grid) if _grid else None
if SCREW_GRID_M is not None and not (0. < SCREW_GRID_M <= GRID_LIMIT
                                     and SCREW_GRID_M + HEAD_DIAMETER / 2 <= BOARD_HALF_HEIGHT):
    raise ValueError(f"SONIC_GSR_SCREW_GRID_M must be in (0, {GRID_LIMIT}] m with the head inside the board")
# (offset_y, offset_z) in screw/task axes: +Y along the board (robot left), +Z up. Index 4 = centre.
GRID_CELLS = [(dy * (SCREW_GRID_M or 0.), dz * (SCREW_GRID_M or 0.))
              for dz in (1, 0, -1) for dy in (1, 0, -1)] if SCREW_GRID_M else [(0., 0.)]
# Steel bit on steel socket: Coulomb mu for the hex bit, the six socket faces and the socket floor.
# The drill/screw USDs bind no physics material, so they get the Newton default mu 1.0 (the same default
# shows on the robot and floor geoms of exports/sonic_rt758_scene/sonic_rt758_mujoco.mjb, while materials
# with an explicit mu keep it, e.g. RT758 0.65). Steel on steel: dry static 0.5-0.8, kinetic 0.42; greased
# static 0.16 (MISUMI coefficient-of-friction table); hard steel dry sliding 0.42, greasy 0.029 (NASA RP-1228
# Fastener Design Manual, Table IV). Default 0.42 (dry sliding). MuJoCo uses max(mu1, mu2) per contact pair,
# so all three geom groups are set. SONIC_GSR_BIT_MU overrides.
BIT_MU = float(os.environ.get("SONIC_GSR_BIT_MU", "0.42"))
if not (0. <= BIT_MU and math.isfinite(BIT_MU)):
    raise ValueError("SONIC_GSR_BIT_MU must be a finite, non-negative friction coefficient")
if os.environ.get("SONIC_GSR_SEAT_NM"):
    print("[GSR] SONIC_GSR_SEAT_NM is ignored: seat term = SONIC_GSR_END_NM - 2.5 x T0", flush=True)
TURN_ARMATURE = 5e-4  # kg m², effective rotary inertia at 200 Hz
START_FACE = np.array([.42 - TRAVEL - HEAD_LENGTH, -.10, .98])
HOLSTER = np.array([.29, -.205, .88])
YAW90 = (0., 0., 2**-.5, 2**-.5)
def seat_extra(t0):
    """N m added over the last 1 mm so that the total at 15 mm equals END_NM."""
    return max(0., END_NM - t0 * (1. + TRAVEL / (UNDER_HEAD_LENGTH - TRAVEL)))

def thread_friction(depth, t0=None):
    """Dry friction limit in N m. Inputs: observed slide position, initial value T0 (default fixed)."""
    t0 = THREAD_FRICTION if t0 is None else float(t0)
    d = min(TRAVEL, max(0., float(depth)))
    initial = UNDER_HEAD_LENGTH - TRAVEL
    near_seat = max(0., 1. - (TRAVEL - d) / .001)
    return t0 * (1. + d / initial) + seat_extra(t0) * near_seat**2

def vertices(flats):
    theta = np.arange(6) * (math.pi / 3)
    return flats / math.sqrt(3) * np.column_stack((np.cos(theta), np.sin(theta)))

# Bit tip edge rounded with R 1 mm (was a 0.45 x 0.6 mm chamfer). ISO 2936 hex keys: end corners may be
# sharp, rounded or chamfered, radius / chamfer <= (e - s) / 2 (~1.7 mm for this 21.76 mm bit).
# The arc is sampled with BIT_FILLET_STEPS + 1 hexagon sections (convex, so the collision hull is unchanged
# in kind); the tip face is FLATS - 2 R across flats.
BIT_TIP_FILLET = .001
BIT_FILLET_STEPS = 4

def bit_profile(base, tip):
    """(axial position, inset of the flats) pairs: straight hex body, then a quarter-circle fillet."""
    r = BIT_TIP_FILLET
    arc = np.linspace(0., math.pi / 2, BIT_FILLET_STEPS + 1)
    return [(base, 0.)] + [(tip - r + r * math.sin(a), r * (1. - math.cos(a))) for a in arc]

def bit_sections(scan=True):
    base,tip,frame = (.042,TIP_LENGTH,BIT_FRAME) if scan else (.03845,.08205,np.eye(3))
    return [np.column_stack((np.full(6,x), vertices(FLATS - 2. * inset))) @ frame.T
            for x,inset in bit_profile(base, tip)]

def hex_prism_triangles(sections):
    """faceVertexCounts / faceVertexIndices for stacked 6-point sections (same winding as drill.usdc)."""
    tris = [(0, i + 1, i) for i in range(1, 5)]
    for k in range(sections - 1):
        for i in range(6):
            a, b = k * 6 + i, k * 6 + (i + 1) % 6
            tris += [(a, b, b + 6), (a, b + 6, a + 6)]
    t = (sections - 1) * 6
    tris += [(t, t + i, t + i + 1) for i in range(1, 5)]
    return [3] * len(tris), [v for tri in tris for v in tri]

class ScrewResistance:
    """CPU MuJoCo, one workcell. No motor, position or velocity writes to the screw."""
    def __init__(self, model):
        joints = [i for i in range(model.njnt) if model.joint(i).name.lower().endswith('turn')
                  and 'screw' in model.joint(i).name.lower()]
        if len(joints) != 1:
            raise RuntimeError(f"Expected one WallScrew/turn, found {joints}")
        self.loss = model.dof_frictionloss
        self.dof = model.jnt_dofadr[joints[0]]
        # MuJoCo frictionloss is a soft constraint: with the default dof_solref (.02, 1) / dof_solimp
        # (.9, .95) it creeps under any torque below the loss (offline mujoco test, head inertia
        # 1.2e-4 kg m^2, loss 0.8 N m: 0.3 N m -> 2.5 rad/s). Make the turn friction nearly hard
        # (same timeconst as the stops; >= 2 x 5 ms step): 0.3 N m -> 0.001 rad/s, 1.5 N m still turns.
        # Re-applied every update(): Newton SolverMuJoCo maps joint friction solref/solimp (solreffriction /
        # solimpfriction) and joint_friction onto dof_solref / dof_solimp / dof_frictionloss, so a later
        # Newton-side joint property write can restore the soft defaults.
        self.solref, self.solimp = model.dof_solref, model.dof_solimp
        self.hard_solref = np.array([.010, 1.])
        self.hard_solimp = np.array([.9999, .9999, .001, .5, 2.])
        self.overwrites = 0
        self.t0 = THREAD_FRICTION
        self.start_turn = 0.
        self.level_counts = {v: 0 for v in THREAD_NM_LEVELS} if THREAD_NM_LEVELS else {}
        self.cell = len(GRID_CELLS) // 2
        self.cell_counts = [0] * len(GRID_CELLS)
        self.model = model
        self.rng = np.random.default_rng()
        slides = [i for i in range(model.njnt) if model.joint(i).name.lower().endswith('insertion')
                  and 'screw' in model.joint(i).name.lower()]
        if len(slides) != 1:
            raise RuntimeError(f"Expected one WallScrew/insertion, found {slides}")
        # Stop compliance must not let the head sink past the wood at high torque.
        stops = slides + joints
        model.jnt_solref[stops,:] = [.010,1.]
        model.jnt_solimp[stops,:] = [.9999,.9999,.0001,.5,2.]
        # Grid joints (offset_y / offset_z): locked at the episode value by a zero-width joint range.
        grid = {}
        for i in range(model.njnt):
            name = model.joint(i).name.lower()
            for axis in ("offset_y", "offset_z"):
                if 'screw' in name and name.endswith(axis):
                    grid.setdefault(axis, []).append(i)
        if SCREW_GRID_M is not None and sorted(grid) != ["offset_y", "offset_z"]:
            raise RuntimeError("SONIC_GSR_SCREW_GRID_M needs screw_m30.usdc with offset_y/offset_z "
                               "(assets/make_screw_m30.py)")
        if any(len(v) != 1 for v in grid.values()):
            raise RuntimeError(f"Expected one WallScrew offset_y and offset_z, found {grid}")
        self.grid_joints = [grid[a][0] for a in ("offset_y", "offset_z")] if grid else []
        # The board has no pilot hole: the shank never collides (it sits inside the wood).
        # Same match as contact_trim._shank_geoms: last path segment "shank", else containing "shank".
        # Native MuJoCo names are USD paths ('/' kept or replaced by '_').
        names = [model.geom(i).name for i in range(model.ngeom)]
        screw = [i for i, n in enumerate(names) if 'screw' in n.lower()]
        last = {i: names[i].rsplit('/', 1)[-1].lower() for i in screw}
        shank = [i for i in screw if last[i] == 'shank'] or [i for i in screw if 'shank' in last[i]]
        if len(shank) > 1:  # keep the colliding one(s) if a visual copy shares the name
            shank = [i for i in shank if model.geom_contype[i] != 0 or model.geom_conaffinity[i] != 0]
        if len(shank) != 1:
            raise RuntimeError(f"Expected one WallScrew shank geom, found {len(shank)}; "
                               f"WallScrew geoms={[names[i] for i in screw]}")
        model.geom_contype[shank] = 0
        model.geom_conaffinity[shank] = 0
        # Stiffen only the small hex mating faces. Preserve hand, wall and floor settings.
        faces = []
        for i in range(model.ngeom):
            name = model.geom(i).name.lower()
            if ('drill' in name and 'hex_bit' in name) or ('screw' in name and 'rim' in name):
                faces.append(i)
        if len(faces) != 7:
            raise RuntimeError(f"Expected bit and six socket faces, found {len(faces)}")
        model.geom_solref[faces,0] = .010
        model.geom_solimp[faces,:2] = [.995,.999]
        floor = [i for i in range(model.ngeom) if 'screw' in model.geom(i).name.lower()
                 and model.geom(i).name.rsplit('/', 1)[-1].lower().startswith('floor')]
        self.steel = faces + floor
        before = sorted({round(float(model.geom_friction[g, 0]), 4) for g in self.steel})
        model.geom_friction[self.steel, 0] = BIT_MU
        print(f"[GSR] bit/socket steel friction mu {before} -> {BIT_MU} on {len(self.steel)} geoms "
              f"(hex bit, 6 socket faces, {len(floor)} socket floor)", flush=True)
        self.update(0.)

    def update(self, depth):
        if self.overwrites >= 0 and not (np.allclose(self.solref[self.dof], self.hard_solref)
                                         and np.allclose(self.solimp[self.dof], self.hard_solimp)):
            self.overwrites += 1
            if self.overwrites == 2:  # the first write is the initial one in __init__
                print(f"[GSR] screw turn friction solref/solimp was reset by the solver to "
                      f"{self.solref[self.dof].tolist()} / {self.solimp[self.dof][:2].tolist()}; "
                      f"re-applied every physics step", flush=True)
        self.solref[self.dof] = self.hard_solref
        self.solimp[self.dof] = self.hard_solimp
        self.loss[self.dof] = thread_friction(depth, self.t0)
        self.model.dof_armature[self.dof] = TURN_ARMATURE
        for eq_i in range(self.model.neq):
            if self.model.eq_obj1id[eq_i] == self.model.dof_jntid[self.dof]:
                self.model.eq_solref[eq_i] = self.hard_solref
        self.model.geom_friction[self.steel, 0] = BIT_MU  # re-applied like the turn friction solref
        for joint, value in zip(self.grid_joints, GRID_CELLS[self.cell]):
            self.model.jnt_limited[joint] = 1
            self.model.jnt_range[joint] = (value, value)
            self.model.jnt_solref[joint] = self.hard_solref
            self.model.jnt_solimp[joint] = (.9999, .9999, .0001, .5, 2.)
            self.model.dof_armature[self.model.jnt_dofadr[joint]] = GRID_ARMATURE

    def randomize(self):
        """New T0 for the episode: least-recorded level (SONIC_GSR_THREAD_NM_LEVELS), uniform draw
        (SONIC_GSR_THREAD_NM_RANGE), else the fixed value. Returns T0."""
        if THREAD_NM_LEVELS is not None:
            fewest = min(self.level_counts.values())
            self.t0 = float(self.rng.choice([v for v, n in self.level_counts.items() if n == fewest]))
        elif THREAD_NM_RANGE is not None:
            self.t0 = float(self.rng.uniform(*THREAD_NM_RANGE))
        return self.t0

    def draw_cell(self):
        """Screw grid cell for the episode: fewest recorded episodes first (ties at random). Returns index."""
        fewest = min(self.cell_counts)
        self.cell = int(self.rng.choice([i for i, n in enumerate(self.cell_counts) if n == fewest]))
        return self.cell

    def count_episode(self):
        """Called once when an episode starts recording; balances T0 levels and screw grid cells."""
        if self.t0 in self.level_counts:
            self.level_counts[self.t0] += 1
        self.cell_counts[self.cell] += 1

    def draw_start_turn(self):
        """Initial screw turn [rad] for the episode (SONIC_GSR_START_TURN_DEG), else 0."""
        self.start_turn = (math.radians(float(self.rng.uniform(*START_TURN_DEG_RANGE)))
                           if START_TURN_DEG_RANGE is not None else 0.)
        return self.start_turn

class SeatingClutch:
    """Approximate disengagement at head seating. Only changes drill commands."""
    def __init__(self, ramp_steps=15):
        self.ramp_steps = ramp_steps  # MuJoCo contact settling at 200 Hz
        self.tripped = False
        self.last = None
        self.remaining = 0

    def command(self, target, depth):
        if target <= 0.:
            self.tripped = False
        elif not self.tripped and self.last is not None and self.last < TRAVEL-.000005 <= depth:
            self.tripped = True
            self.remaining = self.ramp_steps
        self.last = float(depth)
        if self.tripped:
            self.remaining = max(0,self.remaining-1)
            return target * self.remaining / self.ramp_steps
        return target

def seated(depth, turn):
    return depth >= TRAVEL - .0002 and turn >= (TRAVEL - .0002) / LEAD_PER_RAD
