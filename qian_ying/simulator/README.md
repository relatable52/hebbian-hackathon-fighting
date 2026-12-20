# Practice-key SO-101 scene

The scene uses the same RUA soft-gripper SO-101 and MuJoCo fixture as the team's
robot simulator. The reference object is the plastic key supplied with the
[4M KidzLabs Giant Visible Padlock, item 03445](https://www.johncoproductions.com/products/4m-kidzlabs-giant-visible-padlock).
The kit has interchangeable key teeth. This model uses the configuration in
the team's photograph. Product listings give the package dimensions; the key
dimensions below are estimates for the grasping simulation, in metres in MJCF
and RUA:

| Part | Dimensions |
| --- | --- |
| Key | 90 mm long, 37 mm maximum head width, 4 mm thick |
| Key ring hole | 8.4 mm diameter |
| Platform | 110 × 84 × 35 mm |

The raised platform starts at X = 190 mm, centred at Y = 0. The key initially
lies at X = 225 mm, Y = 0, with its bow toward the robot. Its head extends
approximately 10 mm over the platform edge. The key has a free joint and
16 convex collision meshes. The visible mesh includes the bow hole and three
triangular blade features. Mass is about 7.8 g, estimated using plastic density.
The geometry and friction are starting estimates for simulation.

## Preview the scene

From `qian_ying/`, use the sibling RUA checkout's prepared MuJoCo environment:

```sh
../../rua/examples/mujoco_sim/.venv/bin/python simulator/key_sim.py --check
```

Save images and the placement check:

```sh
MUJOCO_GL=egl ../../rua/examples/mujoco_sim/.venv/bin/python \
  simulator/key_sim.py --check --render runs/key-platform-preview
```

For an interactive desktop simulation, use `--viewer` instead of `--check`.
The standalone check advances the physics for two seconds and verifies that the
key remains on the platform with low residual velocity and no robot contact.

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
also exposes `sim_overview`, `sim_wrist`, `sim_key_overhead` and
`sim_key_closeup` through the simulator camera service.

The plant writes `key-state.json` into the socket directory at 20 Hz with the
key pose, named sites and contact observations. This is simulator ground truth
for evaluating grasp/contact experiments.

## Verified placement

The key settled on the platform in both a standalone MuJoCo check and a local
RUA-connected test. The latter reported the bow grasp site near (196, 0, 39) mm.
RUA's pose-preview API accepted downward hover poses at 25, 35 and 40 mm above
that site, using the simulated arm's specified jaw yaw of π/2. These preview
results establish a reachable hover point. A later grasp trial must evaluate
the actual contact and clearance with the platform and key geometry.

The named `key_head_grasp` site is attached to the free key body so its world
coordinates follow any simulated sliding or lifting. The `key_tip` site tracks
the tip of the blade. The model permits the key to move through physical contact.

## Regenerate the key geometry

`generate_key_assets.py` produces the two checked-in MJCF mesh and geometry
includes. To change the approximate silhouette, edit its dimensions and points
and regenerate with a Python environment containing Shapely. The normal
simulator runtime loads the existing assets without requiring Shapely.
