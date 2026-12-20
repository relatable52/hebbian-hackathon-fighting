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
| Platform | 110 × 84 × 35 mm |
| Mounted padlock | Approximately 149 mm tall (body and shackle) |
| Red housing | 78 mm wide × 34 mm deep × 89 mm high |
| Black-and-white holder | 136 mm wide × 64 mm deep × 208 mm high |
| Keyway | 22 × 6 mm opening, 57 mm blind channel |

The raised platform starts at X = 190 mm, centred at Y = 0. The key initially
lies at X = 225 mm, Y = 0, with its bow toward the robot. Its head extends
approximately 10 mm over the platform edge. The key has a free joint and
16 convex collision meshes. The visible mesh includes the bow hole and three
triangular blade features. Mass is about 7.8 g, estimated using plastic density.
The geometry and friction are starting estimates for simulation.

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
  simulator/key_sim.py --check --render runs/lock-platform-preview
```

For an interactive desktop simulation, use `--viewer` instead of `--check`.
The standalone check advances the physics for two seconds, verifies that the
key remains on the platform without arm contact, and checks the keyway.
It samples the aligned key at 1 mm depth increments through 55 mm of insertion,
verifies that the housing blocks a key offset by 8 mm, and confirms contact
with the depth stop. These are geometric contact checks at assigned key poses.
The render includes the whole workbench, the key views, the front of the
mounted lock and a close-up of the upward-facing keyway.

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
truth for evaluating grasp and insertion experiments.

## Verified placement

The key settled on the platform in both a standalone MuJoCo check and a local
RUA-connected test. The latter reported the bow grasp site near (196, 0, 39) mm.
RUA's pose-preview API accepted downward hover poses at 25, 35 and 40 mm above
that site before the lock was added, using a jaw yaw of π/2. These preview
results establish a reachable hover point. A later grasp trial must evaluate
the actual contact and clearance with the platform and key geometry.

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

## Regenerate the key geometry

`generate_key_assets.py` produces the two checked-in MJCF mesh and geometry
includes. To change the approximate silhouette, edit its dimensions and points
and regenerate with a Python environment containing Shapely. The normal
simulator runtime loads the existing assets without requiring Shapely.

The padlock's fixture, housing and collision dimensions are in
`assets/lock_fixture.xml`. If the slot dimensions change, update the visual
core dimensions in `generate_lock_assets.py` too and run it to regenerate
`assets/lock_meshes.xml`.
