# Picking up an overhanging key with the SO-101

Pinch **the two broad, flat faces of the key head** like a thumb and finger.
The blade rests on the support, pointing away from the arm. Leave the whole
head overhanging toward the arm. The open fingers approach horizontally
from the free end. The lower, fixed finger slides under the head and the
moving finger closes from above. The blade stays clear of the jaws.

Run these commands from this directory. The simulator and image detector
work offline. Only `key_servo_hw.py` below connects to the physical arm.

## Closed-loop wrist alignment

```bash
./key_pick_sim.py --servo --shift-mm 7 --angle-deg 5
```

This local test shifts the key sideways 7 mm after the first frame. OpenCV
measures the teal key in each new wrist view. The controller uses the head's
pixel error to adjust shoulder pan and wrist flex as the shoulder lowers.
It recomputes the mapping to the key plane at each pose. Sampling intervals
are 500 ms above 4 pixels of error and 200 ms near alignment in **simulation
time**. The pixel limits scale with image width. No vision API is used.

At 320 × 240, two consecutive readings within 1.25 pixels at the final
observation height produce `WRIST_ALIGNED=1`. The simulator plans insertion
from the last measured pose. During the wrist turn the key becomes nearly
edge-on, so visual corrections end before insertion. Contact and clearance
checks then determine `SIMULATED_PICKUP_VERIFIED=1`. Motion of the key after
the last observation can invalidate the grasp.

## SO-101 wrist alignment on an already held arm

`key_servo_hw.py` is a separate **alignment-only** command. It reads the
assigned RUA wrist stream, uses the grey-key detector and leaves the arm
holding. It never enables the arm, closes the fingers or starts the lift.
The physical wrist requires its own calibration. Use it only with permission
to read the wrist frames. No laptop webcam or hosted vision model is used.
RUA may require session recording.

1. Use the fixed blue stand, full grey key pointing right in a 320 × 240
   image, and a clear elevated observation pose. The arm must be holding a
   completed RUA move. Use the same jaw opening, camera mount and key height
   for all three views. Set `RUA_WRIST_CAMERA` in the local `.env`.
2. With the key fixed at the desired alignment, collect three measurements.
   Take the first at the aligned pose, the second with a small shoulder pan
   offset, and the third with a small wrist flex offset from the original
   pose. Position the arm separately under supervision. Each offset should
   be 0.008 to 0.035 rad, produce at least 3 pixels of image motion and keep
   the full key visible. The commands save only features and joint readings.

   ```bash
   ./key_servo_hw.py --sample ref.json
   ./key_servo_hw.py --sample pan.json
   ./key_servo_hw.py --sample flex.json
   ```

3. Return to the reference observation pose. Preview the first correction.

   ```bash
   ./key_servo_hw.py --align ref.json pan.json flex.json
   ```

4. For a supervised alignment, check clearance across the small correction
   range, keep everyone clear and the stop accessible, and append `--execute`
   to the preview command. Each correction is bounded to 0.009 rad at
   0.03 rad/s. A new frame must follow the completed move and settling time.
   Hardware sampling follows the controller and network latency. The loop
   stops on a missed detection, stale feedback, changed hold, excessive
   displacement or lack of convergence. It allows ten frames and 0.045 rad
   total correction. The operator remains responsible for return and shutdown.

Alignment matches a taught image. It does not establish key depth or authorize
replaying a previously saved pickup path from the new pose.

### Optional OpenAI review before alignment

Set `OPENAI_API_KEY` in the ignored project `.env` or the environment.
Keep it out of calibration files and shell history. With the same three
reference files and a stationary arm, preview the reviewed alignment using

```bash
./key_servo_hw.py --align ref.json pan.json flex.json --openai-review
```

This option requests one [Responses API](https://developers.openai.com/api/docs/quickstart)
review using [GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra) with extra-high (`xhigh`) reasoning effort, a 384-token output cap,
`store=false` and no automatic retry. Each invocation, including preview,
can incur a charge. The request contains the reference and two current
detections. Each consists of head pixel coordinates, blade angle, apparent
head width and length. Images, robot identifiers and joint readings remain
local to the RUA setup. The [structured response](https://developers.openai.com/api/docs/guides/structured-outputs)
can flag an inconsistent or uncertain detection. It cannot supply movements
or establish physical clearance. The local controller requires a fresh,
matching observation after inference before computing a correction.

Use the same command with `--execute` only for a supervised alignment.
The default loop without `--openai-review` makes no OpenAI calls.

### Local bench result

The supervised wrist alignment on 20 December 2026 used only the robot's
320 × 240 wrist stream and the arm encoders. A first shoulder probe moved
only 0.003 rad and the fit was rejected. Probing in the opposite direction
gave 0.0184 rad of measured pan and 8 pixels of vertical displacement.
The loop reduced a 10.4 pixel error to 1.1 pixels in five corrections.
Two final frames agreed. After shutdown, a GPT-5.4 nano review of the
saved reference and the two observations at the same offset pose returned
`consistent`. The live trial used the local OpenCV loop alone. This
measurement covers elevated alignment only. Recheck the setup if it moves.

The local files in `config/local_key_servo/` contain the measured features
and joint readings. Keep them local to this arm. For the alignment command,
use `ref.json`, `pan.json` and `flex.json` in that order. The separate
`return.json` and `flex.json` shared the same measured joints on this run.
To inspect what a saved-data review would send, run

```bash
d=config/local_key_servo
rua/examples/mujoco_sim/.venv/bin/python key_review.py "$d/ref.json" "$d/flex.json" "$d/return.json"
```

Add `--send` for a single numerical review, with no robot connection.
A historical review never authorizes subsequent movement.

## Try the simulation

Use the existing [project setup](README.md#rebuild-on-linux). The simulator
uses its own Python environment. The image detector uses Python 3.10+ with
NumPy and OpenCV. Set `VISION_PYTHON` to that interpreter if it is not
`python3`.

```bash
./key_pick_sim.py
./key_pick_sim.py --lateral-mm 4 --angle-deg 5 --video key-face-pinch.mp4 --overlay sim-wrist.png
./key_pick_sim.py --bare          # Negative test, expected to stop before lifting
./key_pick_sim.py --grasp edges   # Earlier top-down grip across the head width
python3 -m unittest -v test_key_pose
```

The default wrist image is 320 × 240. Use `--width 640` for 640 × 480.
In the default single-view mode, OpenCV detects the head and blade in a rendered wrist image. After mapping
the outline onto the key plane, the arm retracts and turns the open gripper
horizontal. It lines up 30 mm short of the pinch position, slides under the
head, raises the fixed finger to meet the underside, and closes. A 12 mm
test lift precedes a full lift to 35 mm above the pinch position.

The key is a free body. The face pinch checks contact positions and normals
on the upper and lower faces. Success requires both fingers to maintain
contact during the lift, at least 2 mm under the whole key after the test
lift, and at least 20 mm after the hold. The camera in the video moves up
at the end to show the blade. The arm keeps its grip horizontal.

**Why the orange pads?** At the configured closed angle of zero, the
unloaded finger meshes leave about 10 mm between the tips. The default
simulation adds a hypothetical 4 mm liner to each finger. With the original
fingers, the lower finger can touch the underside but the upper finger
misses the 3 mm test key. The simulator reports a failed grasp and skips
the lift. No gripper endpoints have been changed. Measure the real closed
gap at the intended contact depth and the actual head thickness before
deciding whether the physical arm needs pads.

**Assumptions for the demo** include a level 40 mm support, a 70 mm long
key with a 30 mm wide head, 3 mm thickness, 13 g mass, a simplified solid
head without the ring hole, modeled pad friction and a known virtual camera.
The horizontal grasp uses a station 370 mm forward of the base, compared
with 200 mm in the edge demonstration. The SO-101 turns at the shoulder,
so the approach follows the radial direction to the head. The demo requires
the blade to be within 13° of that direction. The simulation uses
the pinned SO-101 mesh and actuators with local Jacobian IK and gravity
compensation. It does not exercise RUA's physical controller. Its finger
offsets, joint angles, support height and jaw setpoints are simulation values.
Physical contact, friction, camera distortion and servo tracking remain unverified.

## Check a saved photo

```bash
python3 key_pose.py key.jpg --overlay detection.png
```

For the oblique 320 × 240 wrist view with the grey key on the blue stand,
use the following command when the broad end is on the left and the blade
points right within about 20° of horizontal.

```bash
python3 key_pose.py wrist.jpg --wrist-grey --overlay wrist-check.png
```

This mode uses colour and the change in silhouette width at the neck.
It reports the head centre and a separate orange `pinch_candidate` toward
the neck to avoid the ring hole on this key. The position is a suggestion
in pixels. Check the hole, the available overhang and the full fingertip
footprint separately. It does not measure depth or table clearance. It
rejects missing and multiple candidates. Use a new view if the key appears
edge-on or the lighting has changed.

Use `--roi X Y WIDTH HEIGHT` to isolate one key with a margin around the
entire outline. The **green** line is the detected outline, the **blue**
arrow points from the head toward the blade tip. The **orange** arrow
shows the intended entry direction. The orange circle marks the common XY
target on the two faces. The circle is a visual marker, not a pad footprint.
Use `--grasp edges` to show the alternate contact line.
Image coordinates start at the top left,
with positive v downward. The image angle is measured from image right toward
image down. Never use the image angle directly as wrist yaw.

The detector closes gaps in edges, estimates the long axis and compares
widths along it to distinguish the head from the blade. It expects a head
that is appreciably wider than the shaft. It can miss a reflective or
occluded key or accept another object with a similar outline. Inspect the
overlay. Check that the pinch lands on solid material away from the hole
and the neck. The detector does not verify that the head overhangs or that
the fingers will clear the stand.

## Calibrate one repeatable wrist view

This procedure assumes the key lies flat, with its blade and head on the
same horizontal plane. Gather a ruler, a way to measure the key thickness,
a flat backing for the [printable target](key-calibration.pdf) and an
independently identified robot base origin. If the base origin or axes
are unknown, keep using pixel output until the mount is referenced.

1. **Measure the setup.** Record the support top Z relative to `base_link`,
   the key thickness, head width, head overhang and space under it. Check
   the full lower finger and palm can clear the table during insertion. Add
   thickness to support Z to get the key's top Z. Check that the whole head
   clears the edge and the blade stays stable on the stand.
2. **Print and align.** Print the PDF on A4 at 100%. Verify 100 mm between
   A and B and 60 mm between A and D. Place the cutout on a level backing
   with the printed face at the same height as the **top of the key**.
   Align A to B with base +X (forward), A to D with +Y (left). Measure
   the X and Y of A relative to the base origin. The card supplies spacing
   only. A shifted or rotated card can give a small fit error and still
   put the key in the wrong place.
3. **Save the reference view.** Use the same stationary observation pose,
   resolution, crop and camera for both images. Keep all five rings in
   view and place the expected key region inside A–D. Record the joint
   readings so you can check the pose later. The existing read-only
   commands are `./cartesian_hw.py --state` and
   `./cartesian_hw.py --snapshot board.jpg`. Check the image is current.
4. **Fit the plane.** Replace the three placeholders with measured millimetres.

   ```bash
   python3 key_calibrate.py board.jpg --a-mm X_A Y_A Z_TOP --out plane.json
   ```

   Click the centres of A, B, C, D and E in that order. Right-click undoes
   the last point. Enter saves a new file. Without a desktop, add
   `--pixels uA vA uB vB uC vC uD vD uE vE` using original image pixels.
   The script fits A–D and checks E independently. It rejects errors over
   1 mm. This checks the mapping at those marks. Verify other measured
   points near the actual grasp before trusting the result.
5. **Locate the key.** Remove the target and put the key back on the stand
   with its whole head exposed. Keep the wrist fixed. Capture a fresh
   `key.jpg` from the same view and run

   ```bash
   python3 key_pose.py key.jpg --plane plane.json --overlay detection.png
   ```

   Compare `base_mm.head_width` and `length` against the real measurements.
   `head` is the head centre in base XY. The Z comes from your measurement.
   `head_to_tip_deg` is the planar blade heading from base +X toward +Y.
   For a face pinch, approach from the head toward the blade and close
   vertically. The wrist first needs to rotate out of the camera observation
   pose. The saved overlay shows the
   pixel estimate before perspective correction. Use the rectified
   `base_mm` values for geometry.

**Calibration limits.** The files cannot tell if the camera mount, lens,
wrist, stand or base moved. A change in view or height invalidates this
[planar mapping](https://docs.opencv.org/4.13.0/d9/dab/tutorial_homography.html).
Use the same validated observation pose for every detection. If points
near the image edges drift, correct lens distortion consistently before
calibrating and detecting. A tilted key requires another depth or pose
measurement.

**Before any future physical test**, the installed gripper needs its own
fixed-pad offset, open and closed gap measurements, entry depth and
clearance checks. One finger is fixed, so placing the gripper frame at the
head centre can push the key sideways. Confirm reachability, clear the
entire sweep of people, cables and phones, and use the on-site operator's
supervised procedure. A motor stop alone cannot verify a grasp.
