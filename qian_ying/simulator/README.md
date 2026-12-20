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

## Astra-controlled movement loop

`model_pickup.py` connects the SO-101 workbench to the team's GPT-6.3 Astra
Responses API adapter in `harshdeep/acoustic_robotics/astra.py`. The default
pickup approaches perpendicular to the wide outer edge of the handle/bow.
The key starts with that edge facing the robot. The upper finger slides the bow
to the edge and the lower finger closes underneath. Astra selects individual tool targets and gripper actions.

The observation contract is designed for transfer to the physical SO-101:

- One 640 × 480 RGB frame from the gripper-mounted wrist camera, with the RUA
  nominal mount and 75-degree vertical field of view. Simulator site markers
  and invisible collision geometry are hidden from the image.
- RUA-equivalent joint positions and velocities, measured and commanded jaw
  angle, jaw position error, and tool/camera poses derived from robot kinematics.
- Calibrated platform dimensions in base coordinates and an approximate key
  estimate computed from wrist RGB and the measured platform plane. Estimates
  may be unavailable when the key is occluded.
- Previous command acknowledgements and optional physical microphone audio.

The physical RUA `ArmState` exposes joint measurements, derived tool pose and
measured `gripper_opening` as a fraction of the calibrated jaw endpoints. The
measured jaw angle and position error can be reconstructed from these endpoints
and the last gripper command. A closing-position error that trends toward zero
can indicate that the jaws have slipped off the key.
The real deployment needs its own camera intrinsics/extrinsics, platform survey,
encoder and jaw endpoint calibration. Simulated actuator efforts are omitted
until their units and correspondence to actual motor feedback are established.

The accepted actions are `move_cartesian`, `open_gripper`, `close_gripper`,
`reassess`, `verify_independently` and `abort`. Astra chooses absolute tool XYZ
in metres in `base_link`. The local executor provides calibrated wrist
orientation, joint-limit IK and motion interpolation. While sliding, the
near-edge pressure envelope gradually increases the minimum tool height based
on the surveyed platform edge. The model chooses the individual targets and
requests the separate pressure-easing move and closure. Before requesting final
verification, it must lift to the calibrated minimum tool height and observe a
nonempty gripper encoder gap. Task contact labels,
exact key pose, grasp angle, forces, and clearance are recorded for evaluation
only. They never determine command acceptance or reach the model; fixture
collisions terminate the simulation independently. Final verification ends the
trial after a two-second hold and evaluates opposing-face contact, whole-key
clearance and alignment normal to the selected grasp edge offline.

Configure the hackathon API key through `OPENAI_API_KEY` in the environment
or the ignored `qian_ying/.env` file. From `qian_ying/`, verify access:

```sh
../../rua/examples/mujoco_sim/.venv/bin/python simulator/model_pickup.py --verify-api
```

Then run a wrist-only trial:

```sh
MUJOCO_GL=egl ../../rua/examples/mujoco_sim/.venv/bin/python \
  simulator/model_pickup.py --grasp bow-long-edge --output runs/astra-wrist-pickup
```

Use a new directory for each run. The default action budget is 40, configurable
with `--max-actions`. `model-decisions.jsonl` stores the exact model observation
and the independent evaluator measurements, and `trajectory.jsonl` stores
sampled simulated states. `model-summary.json` contains the final result.
The decision loop requires a live API response for each action.

The perpendicular-grasp `bow-long-edge` run on 20 December 2026 passed the
90° ±5° target in 27 live Astra decisions. Final alignment was 86.4° to the
handle edge, with a two-second hold, 100% opposing-face contact and 25.5 mm
minimum whole-key clearance. A straight blade-edge fit improves the wrist-only
planar alignment estimate. The observation records and evaluator results are
in `runs/astra-wrist-bow-90-final/`. Earlier angle-tuning trials also showed
that lateral adjustments during the slide can rotate the key and that a stable
hold can still fail the alignment check.

To use microphone audio, supply `--microphone --device <index>` to the script.
MuJoCo does not synthesize contact audio; this option records the physical
recording environment. For physical execution, use the RUA hardware runner described below.

Render the recorded wrist-camera motion without additional API calls:

```sh
MUJOCO_GL=egl ../../rua/examples/mujoco_sim/.venv/bin/python \
  simulator/model_pickup.py --render-replay runs/astra-wrist-pickup
```

The output `wrist_replay.mp4` visualizes the measured robot and key states
from the wrist's viewpoint at simulation speed.

## Teammate hardware trial (RUA SO-101)

`../hardware_pickup.py` reuses the same Astra picking rules and wrist RGB
orientation estimator. It obtains the measured tool pose, joint positions,
velocities and jaw opening from RUA. Every movement is proposed by Astra from
current wrist/encoder feedback and previewed by the RUA IK controller. The
controller applies the calibrated tool orientation and near-edge pressure
height, with small waypoints when sliding. No pre-recorded trajectory is used.

**Picking objective.** Approach the wide outer edge of the handle at 90°
(±5°), slide straight with the upper finger, maintain bow alignment, ease
upper pressure at sufficient overhang, close the lower finger under the bow,
and lift in small increments while monitoring the wrist and jaw encoder.
The straight blade edge in the wrist image supplies the planar angle estimate
while the key is on the platform. After lifting, the wrist image and encoder
continue to provide evidence; the flat-plane estimate is disabled.

### Calibrate the physical workbench

1. Connect to the assigned SO-101 using RUA. See the team's [hardware setup](../../amit_kumar/Hebbian_Hackathon/README.md#cartesian-control-on-hardware).
2. From `qian_ying/`, copy the example calibration into the ignored `runs/`
   directory. The example values come from the simulation and a nominal RUA
   gripper profile. Measure the platform bounds and top in `base_link`, the
   shoulder-pan origin, and the approach/closing alignment for the real fixture.
3. Identify the arm-mounted wrist camera. Set its actual image size, vertical
   field of view and camera-to-tool rigid transform. The projection assumes a
   pinhole or rectified RGB image and a camera frame with optical -Z forward.
4. Confirm the physical gripper's calibrated closed/open angles, the opening
   used for the slide, and the RUA gripper force limit for that hardware. A
   0–1 RUA opening represents the measured or commanded jaw angle relative to
   those endpoints. Change `hardware_calibrated` to `true` after calibration.

```sh
mkdir -p runs
cp simulator/hardware_calibration.example.json runs/hardware-calibration.json
```

Create an ignored `qian_ying/.env` with `OPENAI_API_KEY`, `RUA_API_URL`,
`RUA_ROBOT`, and either `RUA_USE_CLI_AUTH=1` (after `rua auth login`) or a
valid `RUA_API_TOKEN`. Use the team RUA-compatible Python environment.

Read-only first model proposal (no motor commands):

```sh
../../rua/examples/mujoco_sim/.venv/bin/python hardware_pickup.py \
  --calibration runs/hardware-calibration.json --output runs/hardware-preview
```

For a supervised trial, enable the assigned arm in RUA and confirm that it is
holding. Run the model-controlled loop with verified physical calibration:

```sh
../../rua/examples/mujoco_sim/.venv/bin/python hardware_pickup.py \
  --calibration runs/hardware-calibration.json --output runs/hardware-trial \
  --execute --speed 0.15
```

Supply `--arm NAME` if the RUA robot has multiple arms. The runner uses only the
calibrated wrist camera and logs the exact observation, proposal, command
outcome and wrist image for each turn. It leaves the arm holding on termination.
RUA job handles are used so an interrupted motion can be cancelled. When Astra
requests final verification, the hardware runner holds for two seconds and
saves the final wrist frame and measured encoder feedback. An operator checks
the achieved angle, clearance and retention on the bench. There is no physical
finger force measurement in this runner. The hardware execution path must be
validated on the assigned robot; simulation contact metrics are evaluator-only.

## Wrist-only lock approach after pickup

`lock_approach.py` continues the model-controlled task from a held key to a
pre-insertion hover above the observed lock slot. Astra selects each tool XYZ,
downward pitch, and radial wrist roll based on the latest wrist RGB frame, joint
encoder and jaw feedback. The executor previews and interpolates that single
target. The approximate lock location comes from the visible red housing and
dark slot in the wrist image, projected onto the surveyed lock-top plane. The
key-tip estimate combines the visible silver tip and a measured protrusion-length
prior. Exact key/slot poses and contacts are evaluator-only.

The original `supplied` fixture remains available. Its 204 mm slot height is
too high for a near-vertical held-key approach in the tested configuration.
The `lowered` setup places the same lock assembly on a 180 mm lower workbench
beside the raised robot and key platform, giving a 24 mm slot height relative
to `base_link`. Astra receives the surveyed height and visually searches for
the lock's horizontal location. Match the physical installation to the actual
reachable and calibrated fixture layout.

Run both reasoning phases from a fresh scene:

```sh
MUJOCO_GL=egl ../../rua/examples/mujoco_sim/.venv/bin/python \
  -m simulator.lock_approach --layout lowered --output runs/pickup-lock
```

For a stage-only experiment, start from a previous successfully verified live
pickup directory. The simulator restores its final measured state without
replaying its motion; subsequent targets are new model decisions:

```sh
MUJOCO_GL=egl ../../rua/examples/mujoco_sim/.venv/bin/python \
  -m simulator.lock_approach --layout lowered \
  --from-pickup runs/astra-wrist-bow-90-final --output runs/lock-approach
```

The approach test ends above the slot before insertion. The independent
simulation verifier checks XY tip error ≤12 mm, 20–45 mm vertical clearance,
blade direction within 45° of downward, no fixture contact, and a stable
two-second hold. These tolerances define staging; insertion requires finer
alignment. On 20 December 2026 the stage-only live Astra trial detected
the visible slot, chose three transport moves and requested verification.
The hold passed with 9.6 mm lateral error, 36.6 mm height above the slot,
41.5° blade tilt from downward, and 100% opposing-face contact
(`runs/astra-lock-approach-03`). Earlier tries lost grip during transport or
the hold. The fresh combined run `runs/astra-pickup-lock-end-to-end` exhausted
its budget during pickup, so the stage-only result establishes the approach
after a verified grasp. Inference pauses MuJoCo physics; physical retention
throughout API latency still requires hardware validation.

Render the observed stage from the wrist:

```sh
MUJOCO_GL=egl ../../rua/examples/mujoco_sim/.venv/bin/python \
  -m simulator.lock_approach --render-replay runs/lock-approach
```

For hardware, survey the lock-top plane and permissible search and movement
bounds; measure the tip protrusion relative to the tool frame with the key
held. Fill `lock_top_plane_m`, `lock_search_bounds_xy_m`,
`held_tip_offset_tool_m`, and `lock_motion_bounds_m` in the calibration file.
Add `--approach-lock` to `hardware_pickup.py --execute` to continue after Astra
requests the pickup hold and measured encoder feedback supports retention.
The same lock agent and camera estimator use live RUA state and the designated
wrist camera. The hardware runner records final wrist and encoder hold evidence
for operator verification. Exact tip clearance and retention force still need
physical measurement; the stage has only been validated in simulation.

## Shallow insertion and local acoustic cues

The experimental `lock_insertion.py` phase asks Astra to align and lower the
held blade into the observed slot. It consumes wrist RGB, encoder/jaw feedback,
the surveyed opening plane and measured key dimensions. The controller previews
model-selected Cartesian/pitch/roll targets; the stable visual slot consensus
and tracked visible blade tip supply approximate spatial errors. The model
selects incremental moves, withdrawals and reassessments. Actual simulator
contact, tip depth and hold measurements are reserved for final evaluation.

From `qian_ying/`, use a previously verified live pickup or lock-approach
checkpoint. This restores the actual recorded final state and then requests
new live model actions:

```sh
MUJOCO_GL=egl ../../rua/examples/mujoco_sim/.venv/bin/python \
  -m simulator.lock_insertion --from-pickup runs/astra-wrist-bow-tuned-01 \
  --layout lowered --output runs/key-insertion
```

A recorded earlier insertion attempt can also be continued with
`--resume-insertion <run-directory>`. Visual memory is reconstructed from
its wrist images and measured robot feedback. In the 20 December trial
`runs/astra-key-insertion-03`, Astra moved the tip 3.2 mm into the slot and
maintained opposing-finger contact through the two-second hold. The tip was
inside the opening, but the trial failed the 5 mm minimum depth criterion.
The earlier tested grasp with -25° wrist roll proved more durable during the
transport than the later near-perpendicular -40° calibration. Subsequent
trials retained the key while realigning, but did not verify deeper insertion.
Turning or unlocking the padlock is outside this phase.

The local `contact_audio.py` monitor reuses the calibrated noise processor and
continuous microphone recording. It evaluates 40 ms spectra with a 20 ms hop
and reports time-stamped broadband/high-frequency excess candidates. The
candidates indicate an acoustic transient; they need not be lock contact or an
insertion click. A controlled-waveform offline smoke test processed 650 hops
with a median processing time of 0.054 ms per block. The wrist-only Astra pickup
run averaged 2.68 s of API response time per decision. These are processing
measurements with different roles, not a measurement of physical microphone
latency or an audio-model API comparison.

An optional real microphone during simulation can be enabled with
`--audio-noise-profile <calibrated.npz> --microphone-device <index>`. Ambient
sounds are labelled as such: MuJoCo does not generate the corresponding
contact sound. To use the detector on hardware, first record idle and
no-contact movements with the actual robot, the chosen microphone and the
motion-conditioned calibration workflow in `../README.md`. The hardware
runner's `--audio-noise-profile` option starts the continuous recording and
matched noise detector. During a fine downward move near the lock, a new
acoustic candidate can cancel the active RUA job, obtain a holding sample and
require Astra to reassess from a new observation. The cancellation path has
been checked with a mocked RUA job, but the microphone/robot response needs
physical validation. A local threshold crossing alone never establishes
successful insertion.

For a later supervised hardware insertion trial, `hardware_pickup.py` also
accepts `--approach-lock --insert-key` and the optional calibrated audio
profile. The hardware driver uses the real wrist feed and RUA pose previews,
with a narrow approach-step limit and measured encoder tracking checks. Confirm
the actual slot dimensions, jaw/force settings, camera calibration and held-key
protrusion before enabling execution. The final operator-confirmation status
contains measured retention feedback and an estimated depth; it is not a
verified physical insertion measurement.

## Regenerate the key geometry

`generate_key_assets.py` produces the two checked-in MJCF mesh and geometry
includes. To change the approximate silhouette, edit its dimensions and points
and regenerate with a Python environment containing Shapely. The normal
simulator runtime loads the existing assets without requiring Shapely.

The padlock's fixture, housing and collision dimensions are in
`assets/lock_fixture.xml`. If the slot dimensions change, update the visual
core dimensions in `generate_lock_assets.py` too and run it to regenerate
`assets/lock_meshes.xml`.
