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
