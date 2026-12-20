# Practice-padlock SO-101 scene

The scene uses the same RUA soft-gripper SO-101 and MuJoCo fixture as the team's
robot simulator. The reference objects are the padlock and plastic key from the
[4M KidzLabs Giant Visible Padlock, item 03445](https://www.johncoproductions.com/products/4m-kidzlabs-giant-visible-padlock).
The kit has interchangeable key teeth. This model uses the configuration in
the team's photograph. Product listings give the package dimensions; the key
and fixture dimensions below are estimates for the simulation, in metres in MJCF
and RUA. The [assembled padlock is listed as about 150 mm long](https://www.coolthings.com.au/kidzlabs-giant-visible-padlock).

| Part | Dimensions |
| --- | --- |
| Key | 90 mm long, 37 mm maximum head width, 4 mm thick |
| Key ring hole | 8.4 mm diameter |
| Platform | 170 × 140 × 35 mm |
| Mounted padlock | Approximately 149 mm tall (body and shackle) |
| Red housing | 78 mm wide × 34 mm deep × 89 mm high |
| Black-and-white holder | 136 mm wide × 64 mm deep × 208 mm high |
| Keyway | 22 × 6 mm opening, 57 mm blind channel |

The raised platform spans X = 190–360 mm and Y = −70–70 mm, with its
top at Z = 35 mm. The key initially lies at X = 265 mm, Y = 0, with its bow
toward the robot and 30 mm inside the pickup edge. The planned sliding direction
is negative X. At the nominal slide goal (217, 0, 37) mm, the bow projects
18 mm beyond the edge and the key's centre of mass remains supported by the
platform, so a jaw can approach the exposed head.

| Named site | World coordinates (mm) |
| --- | --- |
| `platform_edge` | (190, 0, 35) |
| `key_slide_goal` (key body origin) | (217, 0, 37) |
| `key_head_grasp` at the nominal slide goal | (188, 0, 39) |

The key has a free joint and 16 convex collision meshes. The visible mesh
includes the bow hole and three triangular blade features. Mass is about 7.8 g,
estimated using plastic density. The geometry and friction are starting
estimates for simulation.

The fixed padlock and its pictured holder are beside the key platform in
`assets/lock_fixture.xml`. The red transparent housing is on top and the closed
gray shackle hangs downward inside the black U-shaped frame. The white clamp
holds the housing above the frame. A simplified visible core and internal pins
sit behind the red cover. Collision geometry defines a vertical slot with solid
walls and a depth stop; the housing remains fixed and the internal mechanism
and shackle do not unlock or turn yet.

The slot faces upward (+Z), with its opening at (165, 137, 204) mm in the
workbench frame. The entry site's X axis follows the long side of the opening.
The approach and depth sites are key-tip references for future insertion:

| Named site | World coordinates (mm) |
| --- | --- |
| `lock_keyway_approach` | (165, 137, 234) |
| `lock_keyway_entry` | (165, 137, 204) |
| `lock_keyway_depth` | (165, 137, 147) |

When positioning the key, centre its asymmetric blade across the slot.
The simulated key's full blade is offset approximately 3.75 mm from its
body's local X axis (measured along its local Y axis).

## Preview the scene

From `qian_ying/`, use the sibling RUA checkout's prepared MuJoCo environment:

```sh
../../rua/examples/mujoco_sim/.venv/bin/python simulator/key_sim.py --check
```

Save images and the placement check:

```sh
MUJOCO_GL=egl ../../rua/examples/mujoco_sim/.venv/bin/python \
  simulator/key_sim.py --check --render runs/slide-platform-preview
```

For an interactive desktop simulation, use `--viewer` instead of `--check`.
The standalone check advances the physics for two seconds, verifies that the
key remains fully on the platform without arm contact, tests sliding to the
pickup edge, and checks the keyway.
A separate copy of the settled simulation applies a horizontal force to the
key, removes it near the goal, and checks that the key comes to rest at the
edge with the overhanging head and supported centre of mass. The robot is
stationary during this force test.
It samples the aligned key at 1 mm depth increments through 55 mm of insertion,
verifies that the housing blocks a key offset by 8 mm, and confirms contact
with the depth stop. These are geometric contact checks at assigned key poses.
The render includes the whole workbench, the starting key views, final
`key_overhead_at_edge.png` and `key_closeup_at_edge.png` views from the slide
test, the front of the mounted lock and a close-up of the upward-facing keyway.

## Use it with the local RUA simulator

With the RUA server and media companion built according to the
[RUA simulation guide](https://github.com/Hebbian-Robotics/rua/blob/main/docs/simulation.md),
start a server with the provided configuration. This configuration explicitly
selects the simulator driver. From `qian_ying/`:

```sh
work=$(mktemp -d /tmp/key-sim.XXXXXX)
mkdir -p "$work/config/controllers"
cp simulator/config/controllers/main.json "$work/config/controllers/"
RUA_WORKSPACE_DATABASE="$work/workspaces.db" \
  ../../rua/target/debug/hebbian-rua-server serve \
  --config "$PWD/simulator/config/server.json" \
  --configuration-directory "$work/config" \
  --work-directory "$work" --local-only-no-remote-cameras
```

In another terminal, connect the key workbench instead of the RUA example's
default `run.py` plant, using the work directory printed by the server:

```sh
MUJOCO_GL=egl ../../rua/examples/mujoco_sim/.venv/bin/python \
  simulator/key_sim.py --socket-directory /tmp/key-sim.YOUR_DIRECTORY
```

RUA can then address the simulated arm through its normal job API. The scene
also exposes `sim_overview`, `sim_wrist`, `sim_key_overhead`,
`sim_key_closeup`, `sim_lock_front` and `sim_lock_keyway` through the
simulator camera service.

The plant writes `key-state.json` into the socket directory at 20 Hz with the
key pose, named sites and contact observations. The `lock` object includes the
padlock pose, keyway frame, approach, entry and depth. This is simulator ground
truth for evaluating grasp and insertion experiments. The `platform` object
reports the pickup edge, target key-body position and current bow overhang
(positive when the bow extends past the edge).

## Verified placement

The key settled on the enlarged platform in both the standalone MuJoCo check
and the local RUA-connected test. The standalone force test moved the key
47.2 mm toward the robot and left a 17.2 mm bow overhang, with the key at rest
on the platform. The head grasp site finished near (188.8, 0.3, 39) mm.

RUA's pose-preview API accepted downward hover poses at 25 and 35 mm above
the starting head site (236, 0, 39) mm, and at 25, 35 and 40 mm above the
nominal edge head site (188, 0, 39) mm, using a jaw yaw of π/2. The projected
joint poses had no contact with the key, platform or lock in MuJoCo.
The contact-driven pickup demo described below executes the slide, approach,
edge grasp and lift in the standalone physics simulation.

The named `key_head_grasp` site is attached to the free key body so its world
coordinates follow any simulated sliding or lifting. The `key_tip` site tracks
the tip of the blade. The model permits the key to move through physical contact.

After adding the lock, the key again settled on the platform and the connected
RUA plant advertised both new lock camera views and delivered the keyway image.
Position-only tool previews
above the keyway succeeded at Z = 224, 245, 270 and 290 mm (X = 161.25 mm,
Y = 137 mm). Specified vertically downward jaw orientations at these kinds of
heights exceeded the arm's joint limits. A feasible held-key orientation and
collision-free robot trajectory still need to be established before attempting
insertion; the geometric keyway check ran with the key placed directly at test
poses.

## Robot slide and pickup demo

From `qian_ying/`, run the standalone scripted trial with the pinned RUA
SO-101 model and its position actuators. Install FFmpeg for video rendering.

```sh
MUJOCO_GL=egl ../../rua/examples/mujoco_sim/.venv/bin/python \
  simulator/pickup_key.py --output runs/top-bottom-key-pickup --video
```

The fixed finger is above the key and the open moving finger is below the
platform surface. The wrist is pitched downward by 55 degrees and rolled
25 degrees from the vertical-jaw orientation to keep the open lower finger
clear of the base and remain within the SO-101 wrist limits. The fixed upper
finger slides the key toward the pickup edge while the lower finger remains
open. Once the bow overhangs the edge, the upper finger eases its pressure
while maintaining contact and the lower finger closes underneath the bow.
The arm then raises the key and holds it for two simulation seconds.

The key moves exclusively through MuJoCo contact and gravity. The trial uses
the soft-gripper profile's 0.1 rated gripper force fraction and a thin-key
closing target of −0.12 rad, within the pinned model's joint range. The
hardware profile's closed endpoint is currently 0 rad, so the closing target
requires calibration before hardware use.

The reference trial slid the key 51.4 mm, leaving 21.3 mm of bow overhang.
The upper finger contacted the key's upper face throughout the slide;
the lower finger made no contact until closure. Both fingers maintained
opposing-face contacts throughout the two-second hold, with the entire key
at least 27.8 mm clear of the platform. No arm contact with the platform,
lock or floor occurred.

The output directory contains:

- `robot_pickup.mp4` with synchronized overview and close-up views.
- `pickup-summary.json` with displacement, clearance, hold duration,
  finger contacts and phase checkpoints.
- `trajectory.jsonl` with 50 Hz simulated joint targets, measured joint
  positions, tool/key positions, phase and upper/lower face contacts. Joint arrays
  are shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper.
- PNG images at the initial, pressed, edge, grasped and lifted/held states.

Omit `--video` for a faster headless verification. The trial uses direct
MuJoCo actuator targets and simulation ground truth to detect the bow reaching the edge;
RUA job execution and real-world sensing/calibration are separate follow-up
experiments.

## Regenerate the key geometry

`generate_key_assets.py` produces the two checked-in MJCF mesh and geometry
includes. To change the approximate silhouette, edit its dimensions and points
and regenerate with a Python environment containing Shapely. The normal
simulator runtime loads the existing assets without requiring Shapely.

The padlock's fixture, housing and collision dimensions are in
`assets/lock_fixture.xml`. If the slot dimensions change, update the visual
core dimensions in `generate_lock_assets.py` too and run it to regenerate
`assets/lock_meshes.xml`.
