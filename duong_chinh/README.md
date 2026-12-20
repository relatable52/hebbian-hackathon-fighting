# Duong Chinh’s SO-101 simulator and RUA server

## Cube and fixture experiments

Run these from `duong_chinh/` after `just setup`. Both scenes run independently
of RUA and the SO-101.

| Command | Experiment |
| --- | --- |
| `just cube` | Watch an isolated turn with the cube core fixed. |
| `just fixture` | Watch the same turn with a free cube seated in the fixed holder. |
| `just check-cube` | Run both directions in both scenes without a display. Exits nonzero on failure. |

The viewer starts a positive quarter-turn automatically. **T** replays it and
**Y** runs the reverse direction. Every trial starts solved. Close the window
to quit. The terminal prints the measurements after one second of settling.

[The experiment](simulator/cube.py) uses the original XML and texture from
[kevinzakka/mujoco_cube at bfd39af](https://github.com/kevinzakka/mujoco_cube/tree/bfd39af77043a3d9e44898c7db4288882a11ea72)
under [Apache 2.0](simulator/assets/mujoco_cube/LICENSE). At runtime it removes
the six face actuators, sets a 1 ms timestep and tunes contact stiffness.
Two 50 mm wide kinematic pads close to a 57.4 mm gap, rotate around the
vertical axis over two seconds and withdraw. The corners engage the pads
through contact. These idealized pads have no force limit. This experiment
does not establish that the SO-101 can produce the same motion.

The fixture uses [the original STL](simulator/assets/fixture/fixture.stl) in
millimetres, with its seating surface at z = 0 and its base fixed to the table.
The 58 mm opening gives a centered 57 mm cube about 0.5 mm clearance per side.
Box collisions approximate the bottom plate, four low walls and corner posts.
The rounded lips and fillets are visual details. If the STL changes, update
the collision dimensions in `fixture()` too.

Each four-second trial checks all nine top pieces against ±90° relative to
the median lower-piece yaw (less than 5° error). Throughout the trial each
of the 17 lower pieces must stay within 3° of its starting yaw and the core
must stay within 2 mm of its starting position. MuJoCo warnings fail the test.

## SO-101 with the seated cube

Run `just viewer` for the standalone workbench or `just server` and `just sim`
in separate terminals for RUA control. Both use [workbench.py](simulator/workbench.py)
to place the same fixed fixture and free cube on the table. The workbench
has no turning pads or cube motors. The six robot actuators are its only controls.
Physics advances in 1 ms substeps for cube contacts.

Edit [config/workbench.toml](config/workbench.toml) and restart the viewer
or simulator to reposition the fixture and cube together. The centre defaults
to x = 0.22 m, y = 0 m in the table frame, with the robot base at the origin.
Positive yaw is counterclockwise viewed from above. The base rests on the
table at z = 0 and the cube sits on its 2 mm plate.

Run `just check-workbench` after changing placement. It checks the standalone
starting pose, seating, and arm clearance during two seconds of settling.
It does not establish grasp reachability or validate motion paths. Use
`just check-cube` for the separate pad-driven experiments.

## Vertical grasp feasibility

Run `just check-reach` after editing the fixture pose. It checks a local
25 mm descent, closing, a quarter-turn in each direction, release and
retraction. [The offline solver](simulator/reach.py) uses the SO-101 link
geometry for inverse kinematics and MuJoCo mesh distances for fingertip fit.
It samples the turn at 1° intervals, positioning the top pieces at the
intended angle at each sample. No commands are sent to RUA.

![Simulated SO-101 grasp at the default fixture position](docs/grasp.png)

The fixed finger meets the side at 45.6 mm above the table. The moving
finger meets the upper bevel at 57.6 mm. The wrist axis is 22.7 mm off
centre, so coordinate pan, lift, elbow and wrist motion throughout the turn.
For a positive quarter-turn the roll joint travels from 3.1° to 100.8°.

`just sweep-reach` compares 17 centreline positions from 140 to 300 mm,
at zero yaw, without changing your config. For this vertical approach,
180–250 mm passed at 10 mm spacing. The default 220 mm gave the largest
minimum joint margin (5.1°). The sampled fingers cleared the fixture
collision boxes by 19.3 mm and the lower cube layers by 5.1 mm.

These checks cover a centred, solved cube and local approach. They do not
test travel from the folded pose, tracking error, friction or torque. The
upper bevel contact makes slip a priority for the powered trial.

## Standalone MuJoCo viewer

From the hackathon repository root, run the following in a desktop terminal
with `just`, `uv`, Git, and the sibling `rua` checkout available.

```sh
cd duong_chinh
just setup
just viewer
```

After setup, use `just viewer` alone. The first launch may fetch the pinned
MuJoCo XML model and meshes into `../rua/.cache/so101-mujoco-model/`.
The viewer runs its own physics loop without a RUA server or socket.

Left-drag to orbit, right-drag to pan, and scroll to zoom. Press Space to
pause or resume. Expand **Control** in the right panel to adjust the arm
and gripper targets. Close the window to stop the simulation.

Edit [environment.xml](simulator/environment.xml) for the table, floor,
lighting, and camera. [run.py](simulator/run.py) attaches the SO-101 and
sets its starting pose. Restart the viewer to see edits.

## Start the server

Keep the RUA checkout at `../rua`. Install `just`, `uv`, and Rust via `rustup`.
For a fresh checkout, follow RUA’s [native build instructions](../rua/docs/install-from-source.md),
including the media companion build.

From the hackathon repository root, run these commands the first time.

```sh
cd duong_chinh
just setup
just check
just server
```

On subsequent runs, use `just server` from this directory. The local API
listens at `http://127.0.0.1:8792`. Look for `Simulator plant sockets are ready`
to confirm the controller is waiting for a connection.

This starts only the server. The controller allows 120 seconds for an external
simulator to connect. Without one, expect a connection timeout and no joint
feedback. Press **Ctrl+C** to stop the server.

## Synchronous simulation

From `duong_chinh/`, start `just server` in one terminal. Once the plant
socket is ready, run `just sim` in a second terminal. Use `just sim-headless`
instead if you do not need a window. Only one simulator can own the socket.

[connected.py](simulator/connected.py) reads the generated arm configuration,
loads the workbench and uses RUA’s `serve_plants` loop. Each command advances
MuJoCo for the requested interval in physics substeps and returns measured
joint positions, velocities, efforts and gripper angle. The arm starts in
the profile’s rest pose. The viewer shows a copy of the state at up to
60 Hz. You can orbit and zoom, but sliders cannot command the connected arm.

### Observe and grasp without turning

Start a fresh `just server` and `just sim` (or `just sim-headless`) in
separate terminals. To start with a partially turned face, use `just sim 45`
or `just sim-headless -45` in place of the normal simulator command. The
optional initial angle is in degrees from −90 to +90. It defaults to zero.
In a third terminal run `just check-grasp` for a full no-turn cycle with
the default fixture and folded arm.
It takes about 40 seconds. Alternatively, run these commands one at a time.

```sh
just observe     # Read state without enabling the arm
just approach    # Swing clear, unfold and hover with the fingers open
just align       # Lower around the top layer
just grasp-top   # Close, verify both contacts and leave the arm holding
just observe     # Inspect live contacts and jaw opening
just release     # Open, clear the cube, retract and fold
```

`just grasp-top` can also start from rest and run the preceding phases.
Use `just release` before shutting down after an approach, alignment or
grasp. It checks the measured pose before withdrawing. An unrecognized
pose, stale observations or controller fault stops the sequence. There
is no automatic recovery from arbitrary poses.

[Observations](controller/observations.py) combine RUA arm measurements
with MuJoCo cube pose, top-piece angle range relative to the lower pieces,
and current load-bearing finger contacts. Position is in metres and the
core quaternion uses w,x,y,z order. Each contact reports its normal force
in newtons. A finger can have multiple contact points. The `lower` and
`shift` fields are peak lower-piece yaw in degrees and peak core movement
in millimetres since the latest skill began. The two sources are sampled
independently. The reader requires samples younger than 500 ms and less
than 250 ms apart.

[Grasp primitives](controller/grasp.py) use a [pose plan](controller/kinematics.py)
and [RUA jobs](controller/motion.py). Each completed primitive returns its
phase and a fresh observation. Verification requires both fingers on the
top layer across three distinct samples. This checks contact only. It
does not establish that the cube can be lifted. The grasp planner reads the measured top-layer
angle relative to the lower pieces and adds their yaw to find the gripper
orientation in the world. It rotates the wrist offset with the grasp and
checks fingertip gaps on a private model. Only the simulator uses the
initial angle argument. The no-turn test allows up to 2° of change from
the angle observed at command start, less than 3° lower-piece yaw and less than
2 mm core movement.

### Adaptive top-layer turn

Use three terminals in `duong_chinh/` and the default fixture. For example,
start `just server`, then `just sim 45`, then `just turn 90`. Allow about
45 seconds for the complete cycle including folding the arm.

| Initial simulation | Command | Intended motion |
| --- | --- | --- |
| `just sim` | `just turn` | From 0° to +90° |
| `just sim 45` | `just turn 90` | Finish a positive half-completed turn |
| `just sim -45` | `just turn -90` | Finish a negative half-completed turn |
| `just sim 45` | `just turn 0` | Undo a partial turn |

The argument is the absolute top angle in degrees relative to the lower
layers. Targets range from −90° to +90° with at most one quarter-turn per
command. The [turn controller](controller/turn.py) checks both fingers,
measures the remaining angle after gripping, and sends coordinated joint
waypoints at intervals of at most 10°. It allows one slower correction for
a residual over 5° and up to 12° while both fingers still touch the top.
If already within 5° the command exits without moving the arm. A held
grasp then still needs `just release`.

After release and folding, all nine top pieces must be within 5° of the
target. Peak lower yaw must stay below 3°, core displacement below 2 mm,
with no physics warnings or observed arm contacts with the lower pieces
or fixture. Use `just turn-baseline` for the [original trajectory](simulator/turn.py)
from a solved cube. Avoid `just test-motion` near the fixture because its
direct lift can hit the cube.

### Whole-cube grasp and short lift

Start fresh with `just server` and `just sim` at 0°. Run `just check-body`
for a complete grasp, short lift, reseat, release and return. To inspect
a seated hold instead, run `just grasp-body`, then `just observe` and
`just release-body`. Use the body-specific release for this deeper pose.

The optional direction selects which pair of faces the fingers pinch.
The wrist still descends vertically. Use the same direction for acquisition
and release, for example `just grasp-body y` followed by `just release-body y`.

| Short lift test | Fixed jaw | Moving jaw |
| --- | --- | --- |
| `just check-body x` (default) | −X | +X |
| `just check-body y` | −Y | +Y |
| `just check-body y-` | +Y | −Y |

The `x` and `y` trials passed the short lift check. Treat `y-` as experimental.
It held both contacts and raised the cube about 6.3 mm, but the cube still
touched the fixture, so `just check-body y-` reported failure after reseating.

Reversing X would require about −178° of wrist roll at the default fixture.
The wrist range is approximately −157° to +163°, so this pose is unavailable.

The [body routine](controller/body.py) requires load on both fingers with
the fixed finger below the top seam. The moving finger braces the upper
edge. The 8 mm wrist lift includes a lateral correction toward the moving
jaw of 3 mm for `x`, 0.5 mm for `y` and zero for `y-`.
Across five fresh samples the cube must rise at least
2 mm and lose all contact with the holder while maintaining the grasp.
The cube remains inside the wall height during this test. Transport and
reorientation require further testing.

The simulator records contacts and peak displacements for each skill.
The controller requests a fresh baseline through `skill-request` and waits
for the matching `skill_id` in `cube-state.json` in the work directory.
This keeps a previous body grasp from failing the next top-turn check.

Stop the server with Ctrl+C to disconnect the simulator. Closing the viewer
first triggers a controller disconnect. Restart the server before reconnecting.

### Experimental full lift

Start a fresh server and simulator at 0° for each trial. Run `just lift-body x`
or `just lift-body y`. After the short lift check, the controller commands
a total wrist rise of 40 mm. For three simulation seconds it samples finger
load, fixture contact, layer alignment and the lowest cubelet bounding box
relative to the fixture rim. Positive clearance means the entire cube is above it.

Both directions cleared the rim in the initial trials. Clearance fell from
8.5 to 6.3 mm for X and from 10.5 to 9.0 mm for Y. **Reseating failed in
both trials.** The cube tilted and remained in contact with a finger after
opening. The controller checks for residual contact and center error over
2 mm before retracting. Restart both processes after a failed reseat.

### Drop experiments

Run `just check-drops` offline for free drops from rest. Each row reports
pass/fail for −1, 0 and +1 mm X offsets, in that order. Height is the gap
between the lowest cubelet bounding box and the rim. Yaw and pitch are
tested separately. After one simulated second the cube must be within
2 mm of its seated center, with tilt below 2°, piece yaw below 3°, yaw
spread below 2°, low residual velocity and no simulation warnings.

The default contact model uses square-edged boxes. Try
`ROUNDED_FIXTURE=1 just check-drops` to approximate the STL's rounded
inner edges with 2 mm radius capsules and an outer lip. This is an
experimental approximation. It omits part of the curved transition and
does not model material flex. The rendered STL is unchanged.

For a gripper release, start fresh with `just server` and `just sim`,
then run `just drop-body x` or `just drop-body y`. This opens the gripper
after the full lift and three-second hold. A failed seat stops the test.
Restart both processes between trials. For rounded contacts, prefix both
the simulator and controller commands with `ROUNDED_FIXTURE=1`.

### Simulated finger tape

Use three terminals in this directory, starting with a fresh server for each trial.

```sh
just server
ROUNDED_FIXTURE=1 just sim-tape
ROUNDED_FIXTURE=1 just spin-body y
```

Use `spin-body x` for the opposite turn. The default tape experiment sets
sliding friction on both finger meshes to 2.0. Use `just sim-tape 1.5`
to try another value, or `just sim` for the stock 1.0. For headless
runs use `ROUNDED_FIXTURE=1 FINGER_FRICTION=2 just sim-headless`.
The simulator reads this setting at startup. Check `finger_friction`
in `just observe`. The override covers each entire finger mesh and leaves
the cube, fixture, grip command and other friction parameters unchanged.
It does not model tape thickness or compliance. The coefficient is an
experiment and has not been calibrated against a physical tape.

Before release correction, one rounded-fixture trial per axis at 2.0 friction held the cube
through the spin. X reached +89.98° with 5.84 mm clearance and Y reached
−90.29° with 7.48 mm clearance. Both failed the subsequent reseat check.

### Reseat after a clockwise quarter-turn

Run these in three terminals from this directory with a fresh, aligned cube.

```sh
just server
ROUNDED_FIXTURE=1 just sim-tape 2.1
ROUNDED_FIXTURE=1 just spin-body y
```

The Y grasp lifts the
cube and turns it −90° around the vertical axis. The same face stays up.
The controller measures the cube center after the spin and computes a
small joint correction there using the arm Jacobian. The requested
correction is +3 mm in X, +1 mm in Y and −3° pitch. These offsets were
tuned in simulation for this grasp, the rounded rim and taped fingers.

The cube can slip into the fixture during the correction, before the
gripper opens. The controller checks for fixture support or a retained
grasp before opening. It checks seating after release and again after
folding the arm. A pass requires fixture support, no finger contact,
center error at most 2 mm, tilt at most 2°, yaw error below 3° and
aligned cubelets. A cube perched on the rim fails even if its yaw is
correct. Restart both processes before repeating a trial.

In four headless trials at friction 2.1, three completed the full cycle.
Final yaw ranged from −90.15° to −89.55° with center error below 0.22 mm
in the successful trials. One trial caught on the rim with 11.4 mm center
error. These are simulation observations from a small sample.

### Experimental whole-cube spin and drop

Use a fresh `just server` and `ROUNDED_FIXTURE=1 just sim-tape` at 0°.
Run `ROUNDED_FIXTURE=1 just spin-body y` for −90° or
`ROUNDED_FIXTURE=1 just spin-body x` for +90°. This spins all layers
together around vertical, keeping the same top face. The arm follows
ten joint targets to compensate for the offset wrist. The turn starts
after confirming full clearance and replaces the stationary hold.

The controller checks the grasp, rim clearance, body yaw and relative
layer angles at the end of the motion. It only commands a drop after
that check passes. A slipping cube can fall during the turn itself.
Restart the simulation after any failed spin or reseat. Use a fresh
trial for other skills, which assume the original cube orientation.

Initial rounded-fixture trials lost the grasp before commanded release.
With joint speed limits of 0.65 and 1.05 rad/s, X ended near +78° and
Y near −90°. Neither seated. The recipe keeps the lower speed limit.

### Loaded side-face experiments

Start a fresh `just server` and `ROUNDED_FIXTURE=1 just sim-tape` for each
trial. Choose one controller command from the table. The axis argument
selects the initial grasp. The wrist flexes outward about an axis close
to world Y. A preceding spin changes which cube face points upward.
This sequence includes yaw, so it cannot reproduce a pure world-X rotation.

| Controller command | Initial yaw motion | Intended upper face |
| --- | --- | --- |
| `ROUNDED_FIXTURE=1 just flex-body x` | None | +X |
| `ROUNDED_FIXTURE=1 just flex-body y` | None | +X |
| `ROUNDED_FIXTURE=1 just spin-flex x` | +90° | −Y |
| `ROUNDED_FIXTURE=1 just spin-flex y` | −90° | +Y |

The default test stops every 15° up to 90°. Prefix the controller command
with `FLEX_CONTINUOUS=1` to request one uninterrupted flex instead.
At each stop, the controller checks both fingers, rim clearance, cube
center drift in the fixed finger frame (10 mm limit) and maximum cubelet
rotation relative to the core (5° limit). It samples the final hold for
one simulation second and checks that the requested face ends within 10°
of vertical. These trials can drop the cube during motion. The hold check ends when the controller exits. The arm can move as the session closes. Trials end
without attempting release or reseating. Restart after each run.

The successful sequence was `ROUNDED_FIXTURE=1 FLEX_CONTINUOUS=1 just flex-body x`.
Both trials held +X up for one second with 4.2° final error and about
2.4 mm center drift. Both stepped trials lost the cube, as did continuous
Y grasp and all four spin-then-flex trials. These results use simulated
finger friction 2.0 and the rounded fixture.

### Phase 3d.4 — Wrist reorientation feasibility

Run `just check-reorientation` offline. The [study](simulator/reorient.py)
starts with the cube raised 40 mm above its seated position and assumes a
rigid grasp. It samples each wrist joint separately at 1° intervals, checks
joint limits and MuJoCo contacts, and reports the cube center and clearance
above the fixture rim. The default seated center is (220, 0, 30.5) mm.
This skips the lift itself and cannot predict slip, grip force or layer motion.

| Motion from the raised pose | X grasp | Y grasp |
| --- | --- | --- |
| Wrist roll | ±90° possible | −90° possible, +62° limit at 1° resolution |
| Wrist flex toward the base | +4° | +3° |
| Wrist flex outward by 90° | +X up within 0.26° | +X up within 7.06° |

Roll leaves the top face up and moves the center because the grasp is
off-axis. Both grasps share the arm's wrist flex axis. Changing the jaw
direction alone does not select a different face to bring up.

After outward flex, the horizontal tool cannot return the cube center to
the default seat at the same wrist roll. Both elbow branches exceed joint
limits even before checking finger clearance or face alignment. The study
verifies each calculated endpoint by forward kinematics. A useful next
experiment is an outboard support where the arm can set down the turned
cube and regrasp it from above. Its location and clearance still need testing.

## What the justfile does

The [justfile](justfile) runs commands in the shared RUA checkout. It uses
`uv` for the Python environment and Cargo to build and run the Rust server.

| Command | Purpose |
| --- | --- |
| `just` | List the available commands. |
| `just setup` | Sync RUA’s Python dependencies and prepare the pinned SO-101 model files. |
| `just viewer` | Open the standalone interactive MuJoCo workbench. |
| `just sim` | Connect the desktop workbench to RUA. |
| `just sim-headless` | Connect without opening a window. |
| `just turn 90` | Grasp and turn to the requested relative face angle. |
| `just check-body [x/y/y-]` | Grasp, test support with a short lift and reseat the cube. |
| `just check` | Resolve the configured controller and arm without starting devices or checking live feedback. |
| `just server` | Run the local server in the foreground with remote cameras disabled. |

## SO-101 model download

Run `just setup` from `duong_chinh/` to download the
[SO-101 model from Hebbian Robotics](https://github.com/Hebbian-Robotics/so101/tree/cebc667f5c8df182d08f248ce0760b8e4e2e71a0/setup/assets/robot/so101).
RUA uses the Git revision and SHA-256 checksums in
[assets.toml](../rua/robots/so101/assets.toml) to verify the model files.

- `../rua/robots/so101/model/` contains the standard `robot.urdf`, the
  `robot-soft-gripper-camera.urdf` variant, the STL meshes, and `robot-assemblies.toml`.
- `../rua/.cache/so101/` holds the downloaded ZIP archive.

If model files are missing or damaged, rerun `just setup`. RUA restores them
from the cached archive when possible and downloads it again if needed.

## Configuration

| File | What it controls |
| --- | --- |
| [config/server.json](config/server.json) | Server-wide settings passed via `--config`. The empty object uses defaults and makes `config/` the base for profile paths. |
| [config/store/controllers/main.json](config/store/controllers/main.json) | The controller record under `--configuration-directory config/store`. It selects simulator mode and maps the arm named `arm` to `profiles/single.toml`. |
| [config/profiles/single.toml](config/profiles/single.toml) | The `so101-mujoco` robot profile. It inherits RUA’s simulated SO-101 and soft-gripper camera assembly settings. |

Keep arm and deployment settings in the controller record. This version of
RUA rejects top-level `arms` and `controllers` in `server.json`. Run
`just check` after editing the configuration.

The `work` variable in the justfile sets the runtime directory to
`/tmp/hebbian-server`. RUA writes the resolved arm settings and creates
`arm.plant.sock` there. Use a separate work directory for each running server.

## Cube vision, state tracking and solver

[vision/](vision/README.md) is a standalone Python package (`cube-vision`) with
its own `uv` environment for developing face scanning, color resolution, cube
state tracking, Kociemba solving, and single-arm move compilation side-by-side
with the simulator and RUA controller.

```sh
cd duong_chinh/vision
uv sync --python 3.14 --python-preference only-managed
uv run pytest -v
```

### Solve from six face photos

Pass a folder of six cube photos (any filenames, any 90° photo rotation) for a
standard Western cube (`U`=White, `R`=Red, `F`=Green, `D`=Yellow, `L`=Orange,
`B`=Blue):

```sh
uv run python -m cube_vision solve-photos test_photos \
    --infer-faces --auto-orient --mode auto \
    --debug-out debug_out/my_cube.png
```

| Module | What it handles |
| --- | --- |
| [vision/src/cube_vision/scanner.py](vision/src/cube_vision/scanner.py) | Auto 3×3 tile-lattice homography extraction (works on stickerless and stickered cubes), ROI/full modes, glare-trimmed median RGB sampling, synthetic photo generation, and annotated debug PNG rendering. |
| [vision/src/cube_vision/color_resolver.py](vision/src/cube_vision/color_resolver.py) | Center-anchored CIEDE2000 + Hungarian assignment over the 12 edges and 8 corners, minimum-cost parity repair, and `--auto-orient` search across all 4,096 face rotations. |
| [vision/src/cube_vision/cube_model.py](vision/src/cube_vision/cube_model.py) | 3D-derived 54-facelet state tracker, 24-orientation tracker, and Rubik’s cube group invariant checks. |
| [vision/src/cube_vision/solver.py](vision/src/cube_vision/solver.py) | Kociemba two-phase solver and 24-state DP compiler that translates standard 6-face solutions into minimum-cost `REORIENT` + `TURN_TOP` (`U` / `U'` / `U2`) actions with workbench yaw angles (`-90°`, `+90°`, `+180°`). |

See [vision/README.md](vision/README.md) for all CLI options (`--no-z-roll`,
`--no-double-rot`, `roi.json`, `make-sample-photos`, and `solve-string`).

### Phase 3d.5a — Table placement and overhead regrasp

![MuJoCo sequence showing the cube tipping until the red face points up and the planned overhead regrasp](docs/table-handoff.png)

Run the [offline search](simulator/table_reach.py) from this directory.
No server is needed. The command uses the default fixture location.

```sh
ROUNDED_FIXTURE=1 FINGER_FRICTION=2 just check-table
```

The flat-placement sweep samples a 45° bearing from the shoulder pan axis
and radii from 180 to 450 mm in 2 mm increments. It solves both elbow
branches for a horizontal wrist. No sampled flat pose cleared the table
with the existing gripper and camera mount. This result covers the three
tested grasps and the specified approach direction.

An alternative is to touch down on an edge, open the gripper and slide
the fingers out as gravity rolls the cube onto its +X-up orientation.
The search tries three grasps, three radial distances (245, 255 and
265 mm) and three remaining tilt angles (30°, 35° and 40°). Fourteen
of 27 candidates passed with the settings above, and 13 passed with
`just check-table` using stock contacts. These counts describe different
poses, not repeated attempts.

The offline preview uses the X grasp and a 255 mm radius. Flex
outward by 55° above the fixture, then swing toward the 45° bearing and
lower until the cube touches the table with 35° of tilt remaining.
Open to 0.95 radians and withdraw 64 mm along the tool with 1 mm of
additional clearance. The nominal withdrawal speed is 20 mm/s.
The two X candidates below passed with both contact models. Coordinates
are world positions of the cube center in millimeters with tape enabled.

| Radial coordinate | First table contact (X, Y, Z) | Settled center (X, Y, Z) |
| --- | --- | --- |
| 255 mm | 218.6, 180.8, 39.7 | 202.9, 165.0, 28.5 |
| 265 mm | 225.7, 187.9, 39.7 | 209.9, 172.1, 28.5 |

The study assumes an ideal rigid grasp from the raised pose through
touchdown. During opening and withdrawal it prescribes arm joint motion
while MuJoCo simulates the free cube. It checks settling, +X facing up,
cubelet alignment, the empty arm's return to an overhead hover, and an
open descent to a two-finger fit using the measured landing pose.
Path checks are sampled. The powered route below accounts for slip during transport.

### Phases 3d.5b and 3d.5c — table placement and return to the fixture

Use a fresh simulation with the cube aligned in the default fixture.
Run each command in a separate terminal from `duong_chinh`. Wait for
the simulator to connect before starting the controller.

```bash
just server
ROUNDED_FIXTURE=1 just sim-tape
just place-table x
```

The [powered controller](controller/table.py) uses a 24° bearing and
a 255 mm nominal radius. The cube rolls in the taped fingers under load,
so the controller adjusts the shoulder, elbow and wrist targets and
reduces elbow flex during withdrawal. This route is calibrated for
friction 2 on both fingers and the rounded fixture.

The controller grasps the whole cube along X, checks the lift, flexes
the wrist and lowers the cube onto an edge. It checks for table support
before opening the fingers. After withdrawal it checks that the red +X
face points up, the cubelets are aligned and the cube rests on the table
clear of the fixture and fingers. The folded arm can touch the tabletop
at startup, so the controller checks for new arm contact from full lift
through withdrawal.

Allow up to 25 simulated seconds after withdrawal. The face and cubelet
errors must stay within 3° and the center height within 1 mm of 28.5 mm
for half a second. The final center must be within 25 mm of (256, 88) mm
in the table plane. Look for `PASS: +X up on table`.
This is the halfway point. Leave the controller running.

The arm uses the measured center and heading to pick the cube back up.
A 2.5 mm lateral grasp adjustment helps keep the cube level. The arm
checks both fingers for contact, lifts, rotates back to the fixture
heading and checks that the bottom clears the rim. It adjusts the wrist,
opens the jaws above the fixture and moves the fixed finger clear.

The final check requires fixture support, no finger or table contact
with the cube, center error within 2 mm and face, heading and cubelet
errors within 3°. It runs again after the arm folds. Look for
`PASS: +X up in fixture, arm home`. If the cube catches on the rim,
the controller reports failure. Restart both processes with an aligned
cube before another attempt. This experiment covers one X reorientation.
Wait for the final check before starting the next skill.

For a looping preview of the **idealized 45° route** from 3d.5a, run
`just preview-table` without a server. It starts at full lift and assumes
a rigid grasp until touchdown. Use `just preview-table --headless` to
check that trajectory once without opening a window.

### Phase 3d.6a — observing the current top layer

Restart the connected simulator after updating it. Run `just observe`
to inspect `cube.top_face` and `cube.top_pieces`. The solved cube starts
with +Z up. A successful `just place-table x` ends with +X up. The nine
names come from the current cubelet positions, so a piece can join the
top layer even when its name contains no `pZ`.

The simulator reports an unknown face and null turn range when no face
is within 40° of vertical or the layer cannot be resolved into nine
pieces. It measures cubelet alignment relative to the nearest of the
24 valid cube orientations. A completed quarter-turn can therefore be
aligned even when the puzzle is scrambled.

These observations use MuJoCo ground truth.

### Phase 3d.6b — consecutive quarter-turns

Restart the simulator and server once to load the new feedback code.
Keep both running between successful commands. Start with the cube
aligned in the default fixture. Run these commands in the controller
terminal, waiting for each to finish.

```bash
just turn-ccw
just turn-ccw
just turn-cw
just observe
```

Viewed from above, counterclockwise adds 90° and clockwise subtracts
90°. From a solved cube the targets above are +90°, +180° and +90°.
The controller chooses an equivalent wrist angle for each new grasp.
It rounds the measured face angle to the nearest quarter-turn before
adding the requested step. The face must start within 5° of alignment.
Use `just turn 0` to straighten a partially turned face within the original
absolute range. `just turn 90` still requests an absolute target.

Each motion command gets a fresh history for contact and displacement
checks. The cube pose, hinge angles, arm state and MuJoCo warnings persist.
`just observe` reads the current measurements without resetting them.
Stop on a failed check and inspect the cube before continuing.
Run `just test-layers` for offline feedback and controller tests.

With both finger friction coefficients set to 2, relative turns add
1.6° to the first wrist stroke to compensate for measured shortfall.
The final check still compares the released face against the requested
quarter-turn. Absolute turns and stock fingers keep their original motion.

In headless tests, consecutive relative turns passed, as did a clockwise
turn after a successful table reorientation. The reverse order remains
experimental. After a clockwise turn, the cube touched the fixture during
the test lift for `just place-table x`. The controller stopped before the
full lift. There is no automatic retry or sequence executor in this phase.

### Recovering from a failed body lift

Run `just observe` first. If the cube is seated, the fingers are clear
and the arm has already folded, retry the original command directly.
If a Y grasp stopped at `Clear fingers`, run `just release-body y` to
retract and fold. Match the original grasp axis (`x`, `y` or `y-`).
The default is `x`. Release only works at the matching grasp or
alignment pose. It does not reset an arbitrary arm pose.

Check the cube orientation before repeating a spin. If it already spun,
repeating the command could turn it again. If the cube is caught, try `just reset-cube` first. If the
arm is faulted or the pose is unknown, stop the server with Ctrl+C,
wait for the simulator to disconnect, then restart `just server` and
`ROUNDED_FIXTURE=1 just sim-tape` in separate terminals. This starts
a fresh cube and discards earlier moves.

### Manual cube reset

After installing this change, restart the server and connected simulator
once. Wait for any motion command to finish. In the controller terminal run
`just reset-cube` to place the cube directly in the fixture. This preserves
layer turns and snaps the whole cube to the nearest square orientation.
Use `just reset-cube solved` to discard the scramble and restore +Z up.

Both commands work with the connected viewer and headless simulator.
They clear cube velocities and start a fresh measurement baseline. The
arm stays where it is. If it blocks the destination, clear the fingers
first. A partially turned layer that would intersect the fixture can also
prevent a reset. Use solved mode only if losing those turns is acceptable.

### Phase 4a — camera snapshots and top sticker colors

Restart the connected simulator once to load camera snapshots. Use
`just server` and `ROUNDED_FIXTURE=1 just sim-tape` in separate terminals.
In the controller terminal, run `just look` before a move and again when
the arm has stopped. It also works with `just sim-headless`.

Each call creates a new `captures/<timestamp>/` directory and prints
the path to `observation.json`. The JSON includes the capture time,
simulation time, image names, status and a 3×3 `top_colors` array. Read
the rows from top to bottom and each row from left to right as seen
in `top.png`. The timestamp is the simulator sample time in Unix
microseconds in the directory name and seconds in the JSON.

| Image | Purpose |
| --- | --- |
| `top.png` | Fixed overhead view for reading the nine top stickers |
| `corner.png` | Inspect the fixture, tilt and two adjacent faces |
| `overview.png` | Locate the arm and a displaced cube on the workbench |
| `wrist.png` | View through the SO-101 camera, which can crop the cube |

The simulator publishes joint positions with its regular feedback.
A separate process renders the four 640×480 RGB images from one
snapshot. It sends no robot commands. Only overhead pixels are used
for sticker classification. Calibration assumes the current fixture,
camera and simulated lighting. If seams or colors are unclear the
reader returns `status: unclear` and `top_colors: null`. Inspect the
images before continuing. The reader can miss occlusions or misclassify
colors outside its calibration.

A uniform top can look identical after a quarter-turn. Check the
adjacent rows in the corner view and the controller result as well.
This phase does not automatically verify moves or reconstruct hidden
faces. Run `just test-vision` for the offline rendering tests.
