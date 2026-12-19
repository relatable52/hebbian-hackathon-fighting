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
in millimetres since simulator startup. The two sources are sampled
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
2 mm core movement. The original `just turn` routine still requires an aligned, solved cube.

### Turn the top layer through RUA

Run these commands in order in three terminals from `duong_chinh/`.
Use a fresh simulation with the default fixture (220 mm forward, zero yaw),
a solved cube and the folded arm.

1. `just server`
2. `just sim` (or `just sim-headless`)
3. `just turn`

The [SDK routine](simulator/turn.py) swings the folded arm away from
the cube before raising it. It approaches from above, closes the fingers
and follows coordinated joint waypoints at 10° intervals. After the turn,
it opens the fingers, retracts and folds to the side before returning.
Allow about 45 seconds. The older `just test-motion` example lifts directly
through the cube workspace and can hit the cube. Skip it for this setup.

[Simulator feedback](simulator/feedback.py) samples contacts and poses at
RUA step boundaries and publishes `cube-state.json` in the work directory.
The final report requires all nine pieces within 5° of +90° relative to
the lower layers, peak lower yaw below 3°, core displacement below 2 mm,
no MuJoCo warnings, both fingertips observed on the top layer and no
observed robot contacts with the lower pieces or holder. Peak values and
contacts cover the simulator lifetime. Restart both processes for a new trial.

Stop the server with Ctrl+C to disconnect the simulator. Closing the viewer
first triggers a controller disconnect. Restart the server before reconnecting.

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
| `just turn` | Execute and measure one positive top-layer quarter-turn. |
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
