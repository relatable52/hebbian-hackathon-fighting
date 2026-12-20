# SO-101 in MuJoCo

On a fresh checkout, follow the [Linux setup instructions](#rebuild-on-linux)
first. Run `./so101` from this directory. The arm lifts, turns, closes and opens
the gripper, then returns to the center. Press **Enter** in the viewer to
repeat the motion. Drag to orbit, scroll to zoom and close the window to stop.

The labeled arrows at the mount show the robot's base frame in every
viewer. Red **+X** points forward, green **+Y** points left and blue **+Z**
points up. They stay fixed to `base_link` as the arm moves.

| Command | Result |
| --- | --- |
| `./so101` | Run the RUA server, MuJoCo simulator and live viewer together |
| `./so101 --manual` | Open **Control** on the right to adjust five joint targets and the gripper |
| `./so101 --headless` | Execute one RUA job without a window and print the final tool position |
| `./so101 --video demo.mp4` | Run the job and render its measured joint and gripper positions to a video |

The demo uses [Hebbian RUA](https://github.com/Hebbian-Robotics/rua/tree/23c71da5e946dfe5b6e7db82c2907993cdd2837d/examples/mujoco_sim)
with its single-arm profile, pinned soft gripper model and MuJoCo 4.1.0.
The server binds to a temporary loopback port. The launcher starts the repository's
`run.py` physics process and sends an eight-step job through the Python SDK.
Edit `demo_steps()` in [simulate.py](simulate.py) to change that motion.
Joint targets are in radians and gripper openings range from 0 to 1.
The viewer and MP4 use measured feedback from the simulator. Manual mode
drives the same model's MuJoCo actuators directly. All modes are simulation only.
The scene contains no object to pick up. LiveKit and remote cameras are disabled.

## Cartesian control

[cartesian.py](cartesian.py) starts a fresh RUA simulation for one target.
Try this pose to point the fingers down 75 mm above the table, 200 mm
forward from the robot base.

```bash
./cartesian.py --xyz-mm 200 0 75 --rpy-deg 180 0 90 --duration 3
```

The target is the **gripper frame** (`gripper_frame_link`), the nominal midpoint
between the fingers at zero opening. All inputs and reported results use
`base_link`. Positive X points forward, positive Y left and positive Z up.
The tool's local +Z points toward the fingertips, and its local X is the jaw
closing axis.

Use `--xyz` for metres or `--xyz-mm` for millimetres. For orientation, give
fixed-axis roll, pitch and yaw in degrees (`Rz(yaw) Ry(pitch) Rx(roll)`) or a
quaternion in **X Y Z W** order. Omit orientation to let inverse kinematics
choose it. The five arm joints cannot satisfy every six-dimensional pose.
The gripper opening is independent of these joints.

```bash
# Position only. Let RUA choose a reachable orientation.
./cartesian.py --xyz 0.25 0.08 0.15

# Quaternion target. Move on a direct joint-space trajectory.
./cartesian.py --xyz-mm 250 0.6 150 --quat 0.65328148 0.65328148 0.27059805 0.27059805 --direct

# Save timestamped XYZ, XYZW and five joint angles without a window.
./cartesian.py --xyz-mm 250 80 150 --headless --csv trajectory.csv
```

RUA checks the goal before motion. The script samples a straight line in XYZ
and uses MuJoCo's tool Jacobian to solve intermediate joint configurations.
It compensates for gravity in the simulated servos and sends a single timed
move to RUA. RUA checks the trajectory and applies speed, acceleration and
jerk limits. The requested duration is a minimum. Tracking and blending can
cause small deviations from the line. Orientation is constrained at the
endpoint only. If the intermediate XYZ samples are infeasible, the script
tries a joint-space approach. Use `--direct` to request that approach immediately.

**Preview tolerances.** RUA checks for less than 0.5 mm of position error
and 0.005 radians (about 0.286°) of orientation error before moving.
If IK stalls on a specified pose, the script can try one more preview at the
same XYZ with a small yaw adjustment about the shoulder. It prints the
refined result if it meets both limits against the original input.

**Unreachable targets.** Before motion, `POSE_APPROXIMATED=0` means the
selected pose meets the requested IK tolerances. `POSE_APPROXIMATED=1`
means the script will move to an approximate pose. It prints the selected
XYZ and RPY relative to the base and uses a joint-space trajectory to reach it.
It starts with RUA's best projection. If MuJoCo detects an obstructed approach or
endpoint, it checks nearby RUA projections and can use an unfolded waypoint.
For alternatives it ranks position error in metres and, when specified,
orientation error in radians by the sum of their squares. This numerical
search gives the best feasible candidate found. RUA checks the commanded
trajectory. A refusal, missing solution, or execution failure reports an error.

The cyan line shows the intended straight path. The shorter, unlabeled red,
green and blue lines mark the final tool frame. The viewer stays open until closed.
The script reports the settled error against the requested pose. For an
approximation it also reports tracking error against the selected pose.
A successfully tracked approximation exits with status 0. Tracking errors
over 2 mm or 1° cause an error exit. The CSV contains measured
feedback in seconds, metres and radians.

## Cartesian control on hardware

Use [cartesian_hw.py](cartesian_hw.py) with a running RUA server connected to
the calibrated physical SO-101. Follow the pinned RUA
[hardware quickstart](https://github.com/Hebbian-Robotics/rua/blob/23c71da5e946dfe5b6e7db82c2907993cdd2837d/docs/getting-started.md) for a local arm or
[cloud quickstart](https://github.com/Hebbian-Robotics/rua/blob/23c71da5e946dfe5b6e7db82c2907993cdd2837d/docs/cloud-quickstart.md) for an assigned arm.
The script can use the source SDK built by `./setup.sh` or an installed
`hebbian-rua` SDK compatible with your server.
The local SDK defaults to `http://127.0.0.1:8792`. For an assigned arm,
sign in with `rua auth login`. In the ignored `.env` beside the script, set
`RUA_API_URL` from `rua auth status`, `RUA_ROBOT` to the robot ID from
`rua arms robots`, and `RUA_USE_CLI_AUTH=1`. The script requests a temporary
token from the CLI at startup. An exported `RUA_API_TOKEN` takes precedence.
For several arms on one controller, pass `--arm NAME` using the arm role.

Read the measured pose and preview a target while the arm is disabled.

```bash
./cartesian_hw.py --state
./cartesian_hw.py --xyz-mm 200 0 150 --direct
```

The hardware controller reads the arm's configured base pose from RUA.
XYZ is relative to `base_link`, with the same units and orientation
conventions as the simulator. `--rpy-deg` and `--quat` are optional.
The default path previews intermediate XYZ samples every 30 mm, up to
12 segments. Use `--direct` for a single joint-space path to the Cartesian
goal. Every preview must meet RUA's IK tolerance, and RUA plans and checks
the actual motion using the calibrated arm configuration.

For motion, check the physical workspace, keep the power cutoff accessible
and enable the arm in the RUA viewer. Supervise the move.

```bash
./cartesian_hw.py --xyz-mm 200 0 150 --direct --duration 4 --execute
```

The script requests recording automatically when the server requires it.
Use `--record` to request recording on servers where it is optional.
`--execute` submits a job and leaves an already-enabled arm holding the
target. The default joint-speed cap is 0.25 rad/s. The optional `--speed`
and `--duration` control the speed cap and minimum move time.
For a self-contained test on a disabled arm, add `--enable-and-return`.
After a successfully tracked move it returns to the starting pose and turns
off torque, following RUA's normal disable procedure. Keep the return path
clear and the starting pose supported. Ctrl+C requests cancellation of an
accepted job. The script checks the tool pose from RUA's joint feedback at
least 750 ms after completion. A position error above 2 mm or a requested
orientation error above 1° produces an error exit.

### Correct a steady Cartesian error

If the arm is still holding a completed move and missed its target, check
for contact, binding, cable tension or an unexpected load before continuing.
Keep the workspace clear and supervise the arm. Use the **same target** and
any original orientation arguments to preview a single correction.

```bash
./cartesian_hw.py --xyz-mm 350 50 150 --trim
```

The table shows each held joint setpoint, the average measured angle minus
that setpoint, and the proposed command. The script subtracts this error
from a fresh IK solution for the requested pose. If the preview looks
reasonable and the arm can move freely, apply the correction.

```bash
./cartesian_hw.py --xyz-mm 350 50 150 --trim --execute
```

This reads the feedback again and sends at most one slow joint move.
The script skips motion when already within tolerance. It checks the
result against the original target. No correction is saved for later moves.
If tracking still fails, inspect the arm with its operator before continuing.

Trim requires a completed, unrestricted hold within 20 mm of the target.
It checks five samples over at least 0.6 seconds, rejects joint variation
above 0.25° and requires the new IK solution to be within 1° of each held
setpoint. Both the average joint error and the proposed setpoint change
must be within 2° per joint. Speed is capped at 0.05 rad/s. This estimate
assumes the load stays constant. Use an external reference to verify
physical tool accuracy.

### Repeatable joint home

Run `./cartesian_hw.py --home` to compare current encoder readings with a
fixed target of 0° for shoulder pan, shoulder lift, elbow flex, wrist flex
and wrist roll. This check only reads feedback. RUA saves a separate rest
pose when you enable the arm and uses it for the return during disable.

The zero pose extends the tool about 400 mm forward on the soft-gripper
model. Check clearance along the whole sweep, including the wrist camera
and cables. With the arm in `holding`, run the following at the start of
each trial to move to the reference and verify it.

```bash
./cartesian_hw.py --home --execute --speed 0.1 --duration 4
```

The command sends a joint target through RUA and leaves the gripper at
its existing setting. It skips the move if every joint already measures
within 1° of home. After a move, the script waits for a holding sample
at least 750 ms past job completion. It prints each signed joint error
and the largest absolute error. Both commands return success with
`HOME_VERIFIED=1` when all five joints pass. A failed check returns a
nonzero exit code.

The reference helps compare runs. To check physical repeatability, compare
the tool with a fixed mark on the bench each time. Joint readings alone
cannot reveal a shifted base or an incorrect encoder zero.

#### Correct a steady shoulder or elbow error

If RUA completed the zero move and the arm is still holding it, check that
the gripper is unloaded and the arm and cables can move freely. Preview the
correction with `./cartesian_hw.py --home --trim`. The preview reads five
samples over at least 0.6 seconds and prints the proposed setpoints in
the table's joint order. The exit status still reflects the measured pose.

To apply one correction and check the result, run
`./cartesian_hw.py --home --trim --execute`. The controller measures again
and offsets each affected setpoint by 75% of the steady error in the
opposite direction, capped at 1.5° per joint and 0.05 rad/s. Verification
uses the original 0° targets and 1° tolerance.

Trim requires a completed, unrestricted zero move. It rejects sample
variation above 0.25°, errors above 3°, and out-of-tolerance joints other
than shoulder lift and elbow flex. The adjustment only applies to this
hold. If the error persists, inspect the load, cable routing and servo
tracking with the arm operator before another move.

### Hardware camera

Watch the wrist camera in a desktop window. You can leave this running
in a second terminal while using the controller. Press **Q** or **Esc**
to close the window.

```bash
./cartesian_hw.py --live
```

The viewer uses Tkinter and Pillow to request up to five SDK JPEGs per
second. It opens no motion session and saves no images. The footer shows
the frame age when RUA provides a capture timestamp, or time since the
last distinct image was received otherwise.

During a dropout the last picture stays on screen with a red warning.
**DELAYED** means the camera timestamp is at least two seconds old.
**STALE** means the viewer has received no new picture for two seconds
or a request failed. The viewer retries temporary failures automatically.
Wait for the warning to clear before relying on the picture, and keep a
direct view of the arm during motion.

If the feed stays stale, run `./cartesian_hw.py --list-cameras` in another
terminal. If the wrist camera is missing, RUA currently has no available
feed under that name. Check the camera with the robot operator.

List camera names or capture a single JPEG with these commands.

```bash
./cartesian_hw.py --list-cameras
./cartesian_hw.py --snapshot wrist.jpg
```

Set `RUA_WRIST_CAMERA` in `.env` to the listed camera name if it differs
from `wrist`. Pass `--camera NAME` to override the preview or snapshot camera or to
require that feed with `--execute`.
The RUA CLI also provides `rua camera list` and
`rua camera snapshot wrist --out wrist.jpg`.

For live video over LiveKit, use RUA's existing
[TypeScript browser viewer](https://github.com/Hebbian-Robotics/rua/blob/23c71da5e946dfe5b6e7db82c2907993cdd2837d/examples/typescript/viewer/README.md).
After building it according to the [viewer instructions](https://github.com/Hebbian-Robotics/rua/blob/23c71da5e946dfe5b6e7db82c2907993cdd2837d/docs/install-from-source.md#build-the-viewer),
run this from the RUA checkout:

```bash
pnpm start:viewer
```

Open http://127.0.0.1:8793/viewer/ and look under **Workspace** for the
camera feeds. Set the same API URL and robot for the viewer when using an
assigned arm. The [RUA camera guide](https://github.com/Hebbian-Robotics/rua/blob/23c71da5e946dfe5b6e7db82c2907993cdd2837d/docs/cameras.md) covers USB camera
registration, LiveKit and the local JPEG preview option.

## Rebuild on Linux

Run `./setup.sh` to download the pinned RUA checkout into `rua/` and build
the local simulator dependencies. The script uses the workspace's private
Python and Rust tools if present. On a fresh machine, install Git, uv,
rustup with Rust 1.100.1, a C/C++ build toolchain,
CMake, pkg-config, libudev development headers, protoc and an EGL/OpenGL
runtime first. A graphical display is needed for interactive modes.

The SDK is built from the same source as the server for compatibility with
Ubuntu 22.04. [config/controllers/main.json](config/controllers/main.json)
selects the simulator using the checkout's controller configuration format.
The sample server.json inside RUA uses an older layout.
