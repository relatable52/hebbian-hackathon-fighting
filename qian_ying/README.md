# Continuous audio and SO-101 motion capture

The [practice-padlock simulator](simulator/README.md) adds a free 90 × 37 ×
4 mm key, enlarged sliding platform and inverted 4M padlock in its holder to
the team's SO-101 MuJoCo scene. The contact-driven robot demo slides the key
with the upper fixed finger, closes the lower moving finger under the exposed
bow and lifts it.
The [Astra movement loop](simulator/README.md#astra-controlled-movement-loop)
connects the team's API adapter to individual simulated Cartesian and gripper
actions with one wrist RGB frame and encoder-equivalent feedback after every
decision. The default grasp approaches perpendicular to the wide outer edge of the handle. Simulator
contact and key-state measurements are reserved for independent evaluation.
Teammates can follow the [RUA hardware pickup instructions](simulator/README.md#teammate-hardware-trial-rua-so-101) to use the same Astra picking rules on a calibrated physical arm. The [lock approach](simulator/README.md#wrist-only-lock-approach-after-pickup) adds live wrist-only slot detection and model-controlled transport to a pre-insertion hover.

Run the recorder on the computer connected to your microphone. While the team
controls the assigned SO-101 through RUA Cloud, the recorder keeps one
microphone stream open and subscribes to the robot's read-only state and job
events. The audio can later be segmented at movement and contact events.

## Setup

From this directory, on Linux:

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python audio_sync.py devices
```

Connect your microphone and select its input device index. On the current
computer the analog hardware input is device 0. For a USB microphone, run
`devices` again after plugging it in. Choose the physical input and verify
that it responds to sound near the fixture.

Test the input for five seconds:

```sh
.venv/bin/python audio_sync.py record --audio-only --device 0 --seconds 5
```

### Remote test using NVIDIA display audio

The NVIDIA HDMI display output has a PipeWire monitor. On the current computer
the monitor is available through the `pulse` input (device 13). It captures
audio played through the display, including your existing WAV samples. Use it
for remote playback tests while a physical microphone is unavailable:

```sh
PULSE_SOURCE=alsa_output.pci-0000_01_00.1.hdmi-stereo-extra1.monitor \
  .venv/bin/python audio_sync.py record --audio-only --device 13 --seconds 12
```

While recording, play a reference sample in another terminal:

```sh
paplay --device=alsa_output.pci-0000_01_00.1.hdmi-stereo-extra1 sample-01.wav
```

The `PULSE_SOURCE` variable selects the monitor for that command. The live robot
recording command below also accepts this environment variable and device 13.

## Connect to your assigned robot

Install the official RUA CLI using the existing sibling checkout (already
installed on the current computer):

```sh
RUA_INSTALL_DIR="$PWD/.rua-cli" RUA_BIN_DIR="$PWD/.rua-cli/bin" \
  sh ../../rua/scripts/install.sh
.rua-cli/bin/rua auth login
```

Approve the sign-in in your browser. The recorder obtains a token from the
CLI's saved sign-in. You can also supply `RUA_API_TOKEN` through your shell.

List the robots assigned to your account:

```sh
.venv/bin/python audio_sync.py robots
```

Start continuous audio and robot telemetry capture with the chosen microphone
and robot ID:

```sh
.venv/bin/python audio_sync.py record --device 0 --robot YOUR_ROBOT_ID
```

If your account has just one robot, omit `--robot` to select it automatically.
The default API is Hebbian RUA Cloud. Use `--api-url` for a different RUA
endpoint, or `--no-auth` with an unauthenticated simulator server.

Wait for `Robot ... telemetry connected` in the terminal. Then start the trial
from the RUA viewer or agent. Press Ctrl+C after the trial, or give the recorder
a fixed duration with `--seconds 30`.

## Test with the SO-101 simulator

Start a local RUA server and MuJoCo plant using the
[RUA simulation guide](https://github.com/Hebbian-Robotics/rua/blob/main/docs/simulation.md).
From this directory, point the recorder at the simulator's API URL. For example,
with the standard local port and microphone device 0:

```sh
.venv/bin/python audio_sync.py record --no-auth \
  --api-url http://127.0.0.1:8792 --device 0 --seconds 30
```

Wait for the telemetry connection, then run a motion job in the simulator.
For the remote playback test above, select the corresponding monitor device and
play a reference WAV during the job.

### Verified MuJoCo trial

On 20 December 2026, a local SO-101 MuJoCo trial using RUA 0.2.7 and reference
WAV playback through the NVIDIA HDMI monitor produced these results:

| Measure | Result |
| --- | --- |
| Continuous audio duration | 24.04 s |
| Audio blocks at 48 kHz | 1,202 (20 ms each) |
| Dropped audio blocks | 0 |
| RUA telemetry events | 1,512 |
| Moving controller samples within the recording | 730 of 730 |
| Motion job | All four steps completed |

The test used prerecorded reference audio and scripted MuJoCo movements. Its
scope was capture and timestamp alignment. Physical acoustic response and
model-based sound reasoning require further testing.

## Recording format

Each recording has its own directory under `runs/` with:

| File | Contents |
| --- | --- |
| `audio.wav` | Continuous mono 16-bit PCM at 48 kHz by default |
| `audio_blocks.jsonl` | Audio frame indexes, ADC timestamps, callback timestamps and stream status for each block (20 ms by default) |
| `robot_events.jsonl` | RUA arm state, controller samples, command records and job progress with local receipt timestamps and original RUA timestamp fields |
| `metadata.json` | Common clock anchor, sample count, signal level, recording status and stream errors |

Both JSONL files use the same local monotonic clock. Match a robot event's
`local_monotonic_ns` against the start and end timestamps of an audio block,
then use the block's `start_frame` to locate the audio in the WAV file.
`recording_time_s` is measured from the shared clock anchor.

The recorder uses the audio driver's ADC clock when the reported timing is
consistent with callback delivery. Otherwise it estimates the block's start
from the callback and duration, retaining the original driver timestamp in
`reported_portaudio_start_ns`. The sample-clock timestamp tracks the contiguous
PCM frame indexes, which is useful when a driver delivers blocks unevenly.

RUA state also includes `sampled_unix_nano` and command records with
`accepted_unix_nano` and completion timestamps. These come from RUA's server
clock. Controller frames may also carry their own `emitted_unix_nano`
timestamp. Cloud events can arrive late or be replayed after reconnection, so the
local receipt time represents when the recorder learned about the event.
For precise alignment to the remote command timestamps, synchronize the
computer and server clocks or measure their offset and network latency.

Audio status events, dropped blocks, missing robot state or stream interruptions
mark a recording as `partial`. Use `metadata.json` to assess trial completeness.
Recordings and the project's local environments are ignored by Git.

## Integrating live audio into a reasoning loop

`ContinuousMicrophone` also works as an importable blocking PCM source. Open it
once around the full trial and consume blocks from the queue during execution.
The producer callback continues while the application handles each block.

```python
from audio_sync import ContinuousMicrophone

with ContinuousMicrophone(device=0, rate=48_000) as mic:
    block = mic.read(timeout=1)
    print(block.adc_start_ns, block.frames, len(block.pcm16))
```

Keep consuming the queue to avoid overflowing it during longer model or robot
calls. A dedicated consumer thread or task can aggregate several blocks before
handing a window to the reasoning model.

## Calibrate background and motor noise

Use the same input device, physical microphone placement, sample rate and gain
throughout calibration and task trials. Capture 15–30 seconds while the arm is
stationary, preferably powered and holding as it will during the experiment:

```sh
.venv/bin/python audio_sync.py record --device 0 --seconds 20 --out runs/cal-idle
```

Capture several representative **free-space movements with no task contact**.
Start the recorder first, then send the usual arm and gripper motions through
RUA. Include the range of poses, directions and speeds expected in the trial.

```sh
.venv/bin/python audio_sync.py record --device 0 --out runs/cal-motor-1
```

Stop after the movement sequence and repeat with new output paths. Use
`--no-auth --api-url http://127.0.0.1:8792` with the RUA/MuJoCo simulator, including
Amit's simulated SO-101 when its local API is running. A simulated calibration
requires controlled sound playback, since MuJoCo supplies mechanical feedback.
Create separate calibration profiles for simulation and the physical fixture.

Fit the profile from the explicitly labeled idle and motor-only recordings:

```sh
.venv/bin/python audio_sync.py calibrate \
  --idle runs/cal-idle \
  --motion runs/cal-motor-1 runs/cal-motor-2 \
  --out runs/noise-profile.npz
```

The calibration command accepts multiple idle and movement runs. It estimates
the idle power spectrum and associates the free-space motor spectra with each
window's measured joint positions, velocities and gripper direction. The
movement training data comes only from windows with recent RUA feedback and
observed movement. The profile stores the audio device and sample rate so it
can be checked against later captures. Recalibrate after changing the microphone,
its placement, the audio gain, or the robot/noise environment.

### Use the profile during a trial

```sh
.venv/bin/python audio_sync.py record --device 0 \
  --noise-profile runs/noise-profile.npz --out runs/task-trial
```

For an existing recording, apply the same processor offline:

```sh
.venv/bin/python audio_sync.py analyze runs/task-trial \
  --noise-profile runs/noise-profile.npz --out runs/task-trial-offline
```

The live and offline paths use a 40 ms FFT with a 20 ms hop and overlap-add
reconstruction. Each window selects the idle profile or a median of nearby
calibration motion templates. The soft spectral subtraction leaves a residual
noise floor to preserve overlapping sounds. Unknown or stale motion feedback
passes through the original PCM. For an audio-only recording with a profile,
the processor uses the idle profile.

Additional output files:

| File | Contents |
| --- | --- |
| `audio_filtered.wav` | Enhanced PCM aligned to the original sample indexes and total length |
| `audio_features.jsonl` | Timestamp, frame range, RMS, spectral centroid, high-frequency energy, expected noise and excess energy |
| `noise_summary.json` | Output frame count, idle/movement matches and unmatched windows |

The `event_candidate` field reports elevated energy over the calibrated noise
range (6 dB as the initial threshold). It is a screening feature for sound
reasoning. With unmatched motion it is null, and the raw audio is preserved.
Keep `audio.wav` and the telemetry logs for independent evaluation. Validate
the profile on separate no-contact and task recordings to measure spurious
events, missed events and coverage before relying on it for decisions.

### Reasoning interface

The importable `NoiseProcessor` yields a `ProcessedWindow` containing
`raw_pcm16`, `filtered_pcm16`, and `features`. `RobotTelemetry` can receive a
`MotionHistory` to supply the processor with timestamp-aligned robot feedback
without exposing the joint measurements to the reasoning model. The recorder
already connects these components with `--noise-profile`.

```python
from noise_calibration import MotionHistory, NoiseProcessor, NoiseProfile

profile = NoiseProfile.load("runs/noise-profile.npz")
history = MotionHistory(profile.arm, live=True)
processor = NoiseProcessor(profile, history.at)
# Pass history to the RobotTelemetry thread and feed each ContinuousMicrophone
# block into processor.feed(block.pcm16, first_sample_ns=block.adc_start_ns).
# Aggregate the resulting raw and filtered PCM plus features to form model windows.
```

The processor adds one 20 ms audio hop of lookahead. Calibration lookups use
RUA's timestamped local receipt times with a 250 ms freshness limit. For remote
physical experiments, measure the cloud telemetry lag and clock offset during
calibration before interpreting individual transient timings.

Each acoustic candidate records the analysis window start, centre and end,
the strongest excess-energy sample's index and monotonic timestamp, and the
time the detector reported it. Motion feedback is associated independently
with the analysis centre and the candidate peak. The logs include the latest
available controller observation, its age at the acoustic timestamp, and the
apparent difference between the controller's source clock and local receipt
clock. Candidates crossing an idle/movement transition must also exceed the
noise profile at their estimated peak. The movement guard compares the peak
timestamp with the current movement's start. Audio timing discontinuities
larger than one 20 ms hop invalidate the live acoustic guard.

For a microphone connected to a laptop beside the robot, run capture and the
movement-reasoning controller on that laptop so their monotonic times share a
clock. Record the controller's clock difference and transport delay for that
physical configuration before measuring contact-response latency.

### Simulation validation results

In a controlled MuJoCo test on 20 December 2026, a noise profile was learned
from recorded idle and motor-only playback with 904 movement templates. Two
subsequent trials replayed the same reference task recording over synthetic
background tones, using the stationary-idle and movement profiles respectively.

| Condition | Recorded duration | Known noise band reduction | Change in 5–12 kHz power during task audio |
| --- | ---: | ---: | ---: |
| Stationary simulated arm | 14.04 s | 6.93 dB | −0.06 dB |
| Moving simulated arm | 24.04 s | 6.78 dB | −0.09 dB |

Both recordings had zero dropped audio blocks and equal raw and filtered WAV
frame counts. RUA supplied the actual MuJoCo joint measurements. The noise tones
were controlled playback, with prerecorded task audio added for the comparison.
For hardware validation, record fresh background and free-space motion samples
with the physical microphone, then measure the same attenuation and task-band
metrics on held-out trials.

An offline synchronization audit of the 24.04 s moving capture found no
dropped audio blocks and at most 2.58 ms disagreement between block ADC
timestamps and the PCM sample clock. In a separate controlled replay, motor
noise followed the measured moving/idle states and a click from the existing
front-view lock recording was inserted at six known sample positions.
All six peaks were detected within 1.8 ms of their reference position and
matched the expected motion state. These repeated reference clicks test
time alignment and the physical robot's microphone and network timing remain
to be validated.

## Physical Astra pickup and free-space continuation

The supervised physical trial on 20 December 2026 used the measured local
wrist reference files from `amit_kumar/Hebbian_Hackathon/config/local_key_servo/`.
`astra_calibrated_pickup.py` collects a new wrist observation, estimates the
current key placement, retargets the grasp corridor and previews the resulting
poses in RUA. Astra selects batches of up to ten calibrated movements, with
encoder and wrist checkpoint feedback between movements.

The grasp rule is to align the gripper perpendicular to the selected key edge
and centre the broad-face pinch on solid exposed material toward the bow's
neck, with clearance for the lower finger. Iterative wrist-image and measured
tool-height corrections refine that contact before closure. An empty closure
is grounds to reopen and relocate the key. The successful physical retry
confirmed 5.56% gripper opening at contact, 29.9 mm of lift and continued
retention at 4.86% opening. These measurements guide later reasoning with a
fresh observation of the current fixture and key placement.

After verified pickup, `astra_free_space.py` proposes an elevated lift and
retreat using the live wrist image and gripper encoder. The successful trial
used seven small movements in two Astra batches and three wrist images,
raising the tool from 85.99 to 142.97 mm and retreating 31.26 mm toward the
base. The gripper opening remained 4.86% throughout. The validated speed was
0.10 rad/s for this loaded free-space motion. A separate 0.50 rad/s observation
move was stopped by RUA for tracking lag; increased speed requires physical
tracking validation.

From the `qian_ying/` directory, with a compatible RUA 0.3 SDK and local
credentials configured, preview or execute the continuation of a verified held
grasp:

```sh
python astra_free_space.py --output runs/free-space-preview
python astra_free_space.py --output runs/free-space-trial --execute
```

The execution command leaves the arm holding the key after verification.
The run directories store images, decision records and measured outcomes.
Keep the physical calibration references local to their assigned robot.

### Live-run requirement: fast reaction

Use GPT-Realtime-2.1 for visual and acoustic reasoning with low reasoning effort.
The Qian Ying controller uses a persistent Realtime WebSocket, with independently
validated target proposals for each new observation. The `QY_REASONING_MODEL`
environment variable selects `gpt-6.3-astra` for a prior experimental baseline.
Send one current wrist observation per batch of up to ten movements. Evaluate
encoder freshness, gripper retention, wrist tracking and acoustic transients
locally between movements so an event can interrupt the batch immediately.
Request another model decision for a changed scene, unexpected feedback,
an acoustic event, grasp closure, or final verification. Keep the observation
compact, express encoder openings as percentages of range, and include the
latest verified retention baseline. Report model inference time separately
from camera delay, movement time and controller settling. Increase physical
movement speed through verified tracking trials and use the highest validated
speed for the current part of the workspace.

The downward-grasp trial after the verified free-space lift used two Astra
wrist observations and three previewed orientation changes. The arm reached
76.34° downward and held the key for two seconds with the gripper opening
unchanged at 4.86% of its calibrated range. The end pose and held-key feedback
are saved locally in the run directory. The model receives normalized opening
percentages explicitly so it can compare them with the verified free-space hold.

### Physical pickup and lock approach rules

1. Re-localize the key, platform and lock from the current physical wrist camera at the start of each run. Reuse the robot's fixed geometric calibration and verified grasp experience across runs.
2. For pickup, slide the key to an available platform edge when required. Keep the lower finger under the exposed long side, align the jaws perpendicular to the key, and pinch the solid central area to maximize contact.
3. Verify nonempty closure and retention after the first lift. Perform a free-space retention check before transport. Maintain the verified gripper opening during travel and monitor the encoder locally. Invoke grasp-specific model reasoning during insertion or when retention feedback changes.
4. Immediately move to a reachable elevated workspace-observation pose after a verified pickup. Select a wrist pitch and roll that improve the view. Scan the workspace with the wrist camera, using the left side as the initial search region for this fixture.
5. The reasoning model identifies the lock and actual dark slot from fresh wrist RGB. Calibrated camera rays and measured joint poses support triangulation. Re-observe the slot when the fixture moves. The physical slot is on the side of the red housing, so insertion orientation follows the visible opening.
6. Use GPT-Realtime-2.1 for the target and orientation decision with low reasoning effort. Solve joint kinematics and motion interpolation locally, then validate the solution with RUA. Use one wrist image per movement batch of up to ten steps and interrupt the batch on unexpected encoder, camera or acoustic events.
7. Approach the slot with the key retained, align the key blade and its broad face to the opening, and verify clearance before contact. Use small insertion increments with available encoder, wrist and joint-effort feedback. Pause and reassess on contact, tracking lag or an acoustic event. Record the measured result for future trials.

The physical lock discovery and pre-approach trials use `astra_lock_search.py`,
`astra_lock_approach.py` and `astra_lock_align.py`. `astra_lock_local_ik.py`
solves the wrist-localized pre-insertion target using the pinned arm model and
checks the resulting joint endpoint with RUA. The scripts default to a
read-only preview; `--execute` enables the corresponding physical trial.

The physical trial localized the lock from multiple wrist viewpoints, lifted and
retained the key, and reached an estimated 25.7 mm tip-to-slot standoff. Refined
local triangulation found the slot axis to be nearly horizontal and the entrance
normal rotated about 30 degrees from a reachable radial insertion direction.
Local IK could not align the held blade within the opening at that placement.
Contact and insertion remain unverified. The arm returned to its actual saved
rest and the RUA control session ended, with the key still retained at 4.86%
gripper opening. On the next run, position the lock with its opening facing
the robot base and re-localize the fixture from the wrist.

For the nearby laptop microphone, follow the setup and synchronized recording
commands above. The microphone capture must run on that laptop, with a stable
placement under the lock. The local noise profile is specific to its input
position and gain. A live event transport to the remote controller still needs
to be configured, or the controller can run on the microphone laptop.

Offline Realtime API checks on the saved wrist frame returned a validated
slot target in 1.37 seconds, and a saved PCM sample returned a structured
acoustic observation in 1.32 seconds. These checks used the configured
GPT-Realtime-2.1 model and did not connect to the arm.

### Restart refinements

The next supervised trial verified pickup and transport again using
GPT-Realtime-2.1. For a strong wrist-template match, the operator may request
`--grasp-offset-px 15` on `astra_calibrated_pickup.py` to allow a less precise
image alignment. The default is 8 pixels. Contact and retention remain required
before transport. The controller preserves the accumulated trim on resume,
scales an incremental trim within the original correction range, and executes
only the contiguous authorized prefix of a model-selected movement batch.
The model receives compact previous decisions to keep repeated requests small.

For `astra_lock_search.py`, `--scan-left 10` scans ten degrees left and
`--scan-left -10` scans ten degrees right from a verified elevated view. The
latest run confirmed the key remained held at 4.86% opening. Wrist triangulation
again identified the lock opening approximately 30 degrees away from a
reachable insertion direction; insertion was stopped and the RUA connection
closed at the operator's request.
