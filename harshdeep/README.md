# Astra acoustic robotics — offline starter

This folder is the hackathon team's Harshdeep contribution. It contains an offline
controller prototype and 3D viewer for an authorized correct-key manipulation
experiment with a practice fixture. **No GPT-6.3 Astra API calls, RUA API calls,
network service requests, or actual robot motions are made by the mock runner.**
The policy is intentionally scripted. Its results are not evidence of acoustic
reasoning or physical success.

## Quick start (Windows PowerShell)

From the `harshdeep` directory, use Python 3.11 or newer:

```powershell
python -m acoustic_robotics demo --scenario success --trace runs/success.json
python -m acoustic_robotics demo --scenario uncertain --trace runs/uncertain.json
python -m unittest discover -s tests -v
```

Open `web/index.html` directly in Edge or Chrome, or run
`python -m acoustic_robotics serve` and visit http://127.0.0.1:8765/.
Click **Load Python trace**, choose `runs/success.json` or
`runs/uncertain.json`, then use stages, Play or Step. The viewer's original
standalone mode is scripted; loaded mode displays the actual offline controller
event trace. Geometry and motion visualization remain schematic.

Two generated mock traces in `examples/` are also ready to load without running
Python. Optional JavaScript regression check (requires Node.js):

```powershell
node tests/test_trace_replay.cjs
node tests/test_wav_dsp.cjs
```

## Astra decision interface (offline)

Astra proposes one next action per observation. A Cartesian movement response
uses the same reference frame and units as Amit's simulator: `base_link`, +X
forward, +Y left, +Z up, absolute XYZ in metres for `gripper_frame_link`.
Optional `rpy_deg` specifies fixed-axis roll, pitch and yaw in degrees.

```json
{
  "action": "move_cartesian",
  "target": {"frame": "base_link", "xyz_m": [0.2, 0.0, 0.15]},
  "confidence": "high",
  "rationale": "Illustrative free-space target for the offline mock."
}
```

`open_gripper` and `close_gripper` are separate actions. `observe_audio`,
`reassess`, `verify_independently`, and `abort` require no movement target.
The existing `pickup_designated_key`, `approach_fixture`, and
`handoff_audio_only` actions mark stages in the offline sequence. The mock
controller accepts repeated Cartesian proposals within allowed stages and
captures another observation after each action. Once it switches to audio-only,
the camera supplier is detached and the agent session is reset. The controller
refuses low-confidence movement proposals and invalid or ambiguous targets.

Exercise the structured response path using the included illustrative sequence:

```powershell
python -m acoustic_robotics demo --decisions examples/coordinate_decisions.json --trace runs/coordinate_trial.json
```

The trace includes each accepted target and the stated rationale. Load it in
the browser viewer to inspect the proposals. Coordinates in the example are
mock data. The trace is a response replay; actual Astra responses, IK and real
robot movement require the model adapter and calibrated backend. In particular,
the Cartesian script currently starts a fresh simulation per goal, and can
approximate unreachable goals. A closed-loop hardware adapter needs a persistent
robot connection and explicit acceptance checks against the original proposal.

### Live Astra proposal probe

The explicit `astra-probe` command uses `gpt-6.3-astra` through the Responses
API. It sends audio as inline PCM16 at its original sample rate and optional
PNG/JPEG images, requests a strict JSON decision, and prints the validated
proposal and request latency. It never passes a real proposal to a robot.
The project credential is read from `OPENAI_API_KEY` or requested by a hidden
terminal prompt. Keep credentials outside Git.

```powershell
# Synthetic audio, independent audio-only request
python -m acoustic_robotics astra-probe

# A local recording (explicitly sent to the API)
python -m acoustic_robotics astra-probe --wav data/local/replay/clip_01.wav

# Test image plus audio, then a fresh request with audio alone
python -m acoustic_robotics astra-probe --phase ready --image recordings/frame.png --wav recordings/room_test.wav --check-handoff
```

The audio-only request excludes image inputs, visual-phase context and previous
response IDs. The model probe uses low reasoning effort, and a bounded output
and request timeout. The model can abstain by proposing `abort`. See the
[audio understanding guide](https://developers.openai.com/api/docs/guides/audio-understanding)
and [structured outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs)
for the API wire format. This probe is not a continuous real-time hardware loop.

### Continuous microphone and RUA synchronization

The live input path reuses Qian Ying's `ContinuousMicrophone`, `Clock`, and
`RobotTelemetry` from `qian_ying/audio_sync.py`. A dedicated consumer keeps the
20 ms PCM blocks flowing to an archived WAV and a rolling buffer while Astra
is reasoning. Each observation references its precise sample interval in the
continuous recording. Install the microphone dependency in the active Python
environment and list input devices:

```powershell
python -m pip install -r ../qian_ying/requirements.txt
python -m acoustic_robotics devices
python -m acoustic_robotics capture-live --device 0 --seconds 30 --capture-dir runs/live_baseline
python -m acoustic_robotics calibrate-noise runs/live_baseline/audio.wav
```

Use your actual device index. Request an Astra proposal with a fresh one-second
microphone observation, keeping the audio stream open throughout the request:

```powershell
python -m acoustic_robotics astra-probe --microphone --device 0 --window 1
```

Add `--phase ready --image recordings/frame.png --check-handoff` to test a
visual-phase observation followed by a separate fresh audio-only observation.
With `--sync-robot` (and `--robot YOUR_ROBOT_ID` if needed), the same capture
also records read-only RUA events through the signed-in RUA CLI or
`RUA_API_TOKEN` environment variable. For a local unauthenticated RUA simulator,
use `--sync-robot --rua-no-auth --rua-api-url http://127.0.0.1:8792`.

Each live capture directory contains `audio.wav`, `audio_blocks.jsonl`,
`observation_windows.jsonl`, and `metadata.json`. Optional `robot_events.jsonl`
records synchronized telemetry; `astra_proposals.jsonl` contains decision text,
timing and its audio window range. The raw audio and telemetry remain local
except for explicitly requested Astra audio/image observations. Robot telemetry
is never included in the model request. Receipt timestamps for remote RUA
events are affected by network delay. A missing/dropped audio block or broken
telemetry stream marks the capture partial.

### Local SO-101 hybrid rehearsal

`hybrid-sim` loads the pinned official SO-101 soft-gripper MuJoCo model on a
machine with NumPy and MuJoCo. The red fixture is a visual proxy, and the teal
marker is a supplied virtual free-space destination. The local position-only IK
preview animates the articulated robot and measures its final pose. It does not
perform RUA motion control, collision validation, or physical contact physics.

The intended model assets are Hebbian Robotics' `so101` repository at revision
`cebc667f5c8df182d08f248ce0760b8e4e2e71a0`, model path
`setup/assets/robot/so101/robot-soft-gripper-camera.xml`. Prepare the pinned
checkout under `data/local/so101-assets/` or pass its XML using `--model-xml`.

Use the ambient calibration WAV and one or more reference WAV excerpts at the
same sample rate. An offline trial uses scripted decisions and never calls
the API. The live variant sends the selected ambient and mixed interaction audio
to Astra for actual structured proposals; use it only with recordings approved
for API transmission.

```powershell
python -m acoustic_robotics hybrid-sim --ambient data/local/ambient/environment.wav --interaction C:/path/to/reference_excerpt.wav --snr 6 --offline --out runs/hybrid_example
```

Open the generated `runs/hybrid_example/index.html` for the interactive
simulation report. It shows the MuJoCo pose, the movement preview, the exact
audio played during each observation, the selected action, coordinates, and
latency. After the first audiovisual observation, the model receives only audio
and general task context. Remove `--offline` for an authorized live Astra trial.
The nominal SNR is the interaction recording RMS relative to the selected
ambient segment RMS, and the saved mixed signal is scaled to prevent clipping.
Audio evidence is prerecorded and the simulated fixture is not a measured lock
model; seating or physical insertion cannot be assessed from this run.

Open the native interactive MuJoCo viewer independently of the model or robot:

```powershell
python -m acoustic_robotics mujoco-viewer
# Alternatively start at the solved pose from a local trial:
python -m acoustic_robotics mujoco-viewer --trial runs/hybrid_example/trial.json
```

Use the environment with MuJoCo installed. Drag to orbit, scroll to zoom, and
use the native viewer's control panel to inspect simulated joint targets.

### Complete correct-key workcell rehearsal

The `full-sim` command imports Qian Ying's actual checked-in 90×37×4 mm key mesh,
sixteen convex collision pieces, enlarged 170×140×35 mm platform, inverted
padlock and printed holder from `qian_ying/simulator`. It settles the free key
under gravity and checks the 22×6 mm keyway, blocked lateral offset and depth
stop. It then invokes Qian Ying's shared actuator-driven `PickupTrial` to slide
the key towards the platform edge, close the lower finger onto the overhanging
bow, lift and hold for two seconds. The independent evaluator requires opposing
face contacts, clearance and no arm/fixture contacts. The key stays a free body
throughout this skill. The actual simulated tool-to-key transform at the end
of the successful hold is preserved during subsequent kinematic transport and
insertion checks. The lock geometry, grip friction and servo tracking remain
simulation estimates.

```powershell
python -m acoustic_robotics full-sim --ambient data/local/ambient/environment.wav --interaction C:/path/to/contact.wav C:/path/to/transition.wav --setup as_supplied --out runs/full_setup_example
python -m acoustic_robotics mujoco-viewer --trial runs/full_setup_example/trial.json
```

Run the local simulation suite with `--suite` instead of `--setup` to exercise
the original-height lock, opposing platform/key placements, lowered-lock
variants, 6/0/−6 dB nominal SNR and a deliberately offset key. The actual
top/bottom grip makes the required insertion tool pose higher than the arm can
reach in the nominal setup. `--setup as_supplied` preserves the team's platform
and lock positions; `--setup lowered` models a separate workcell level 180 mm
below the robot and pickup platform, with a rotated fixture. These placements
are simulation configurations. The actual hardware layout must be independently
measured and evaluated. Each case has a replay report, `pickup_summary.json`
and `pickup_telemetry.jsonl`; `suite.json` and `index.html` compare expected and
observed pickup and insertion outcomes.

Optional `--vision-python PATH_TO_PYTHON_WITH_OPENCV` invokes Amit's
`key_pose.py` with a rendered close overhead image and the known simulated
top-plane calibration. It checks the image pose against simulator ground truth
and uses the estimated key origin for the slide's initial press location. The
saved `key_observation.png`, `key_plane.json` and `key_overlay.png` expose the
input, virtual calibration and silhouette fit. A failed image or pickup check
holds the trial. Without this flag, the pickup uses the simulated measured key
origin. Physical-camera calibration uses Amit's `KEY_PICKUP.md` procedure and
the actual stationary wrist image; the virtual calibration must be replaced.
The local nominal image test estimated the key origin within 0.89 mm, but the
slide still stopped short of its required edge goal. Image-driven contact
pickup therefore remains a separate validation item for the physical trial.

The browser report's **Play entire trial** button animates the complete sequence
with the recorded acoustic inputs. It also exposes the simulated overhead view
before handoff. For the two interaction windows it reuses Qian Ying's
`NoiseProcessor` with an in-memory ambient-only idle spectrum, preserving the
original PCM and writing the separately enhanced audio. Motor-conditioned noise
templates require the actual motion/no-contact calibration recordings.

The default offline decisions are scripted. The contact pickup uses Qian's
closed-loop simulation skill and the later Cartesian moves use its measured
grasp transform. Only successful pickup and reachable transport allow handoff.
Add `--live` for actual Astra proposals using explicitly approved audio. The
visual-phase prompt asks Astra to select the pickup skill and supplies the
simulated calibrated transport waypoint; after handoff
the model gets only the selected raw audio, prior action and general instructions.
The local simulator validates the proposed action, virtual waypoint and
orientation before moving. If Astra asks to listen or reassess, the virtual
arm holds and receives the next audio window; no seating is fabricated.
The native viewer replays the archived articulated joint and key poses; press
R to restart the replay or Space to pause it.

For the later supervised physical test, the team should use the measured wrist
calibration and gripper geometry with Amit's Cartesian/RUA preview and tracking
checks, and Qian's continuous microphone/telemetry capture. The simulator's
contact truth, grasp transform and seating verifier are local MuJoCo evaluators.
The physical backend still needs independent grasp/clearance checks and a
reachable fixture layout before the audio-only sequence can be exercised.

## Replay the 18 original recordings (no lock or robot required)

Install FFmpeg and ensure `ffmpeg` is available on PATH. From `harshdeep/`:

```powershell
python -m acoustic_robotics prepare-replay --source "C:\Users\harsh\Downloads\HebianOpenAI\Videos"
python -m acoustic_robotics stream-replay data/local/replay/clip_01.wav --window 0.25
```

Preparation decodes the original audio to mono 48 kHz PCM16 without normalization,
creates `data/local/replay/replay_manifest.json`, and keeps all raw WAVs ignored
by Git. If this folder already exists, you can reuse it; choose `--out` for a
different output folder instead of overwriting recordings.

Open `web/index.html`, click **Load recordings**, select the prepared
`data/local/replay` folder, choose a recording, and press Play on the audio
control. The audio playhead drives the actual PCM waveform, FFT spectrogram,
measured spectral features and annotated schematic scene. Positions in the scene
are illustrative; reference annotations are approximate visual labels, not model
predictions. The viewer never transfers files or dispatches model or robot calls.
Choose **Load single WAV** for an arbitrary mono PCM16 recording without labels.
Click **Exit replay** to return to the scripted controller demo.

`stream-replay` exercises contiguous sample windows with a monotonic, original-
speed clock. It reports rolling digital RMS and delivery lag and writes metrics
to `runs/audio_stream.json`. It does not perform classification or send commands.
`TimedReplayAudio` implements the same capture contract as the existing audio
sources. This is a replay harness, not a validated low-latency hardware loop.
The browser and Python replay are independent offline paths (not a shared live
connection). Replay audio metrics can differ from earlier dataset statistics due
to different DSP window sizes and aggregation.

## Components

| Module | Role |
|---|---|
| contracts.py | Typed audio, observation, decisions, execution and provider contracts |
| audio.py | Synthetic PCM, WAV replay, optional mic acquisition, audio ring buffer |
| agent.py | Mock policy with fresh session reset and uncertain-evidence scenario |
| robot.py | Mock robot and intentionally disabled RUA hardware adapter |
| safety.py | State/action allowlist, modality boundary, action budget, fail-closed |
| controller.py | Sequential observe → decide → validate → execute → observe loop |
| trace.py | Timestamped JSON trace; excludes raw audio and camera bytes |
| dataset.py | Verify local reference dataset and split by whole source recording |
| realtime.py | Original-speed PCM window stream, replay preparation and timestamp/lag logs |
| web/ | Orbitable 3D viewer, state inspector, synthetic waveforms, trace replay |
| data/ | Measured aggregate state statistics from the 18 reference recordings |

## Test the planned earbud microphone (only when ready)

```powershell
python -m pip install sounddevice
python -m acoustic_robotics devices
python -m acoustic_robotics record --device 3 --rate 48000 --seconds 3 --out recordings/room_test.wav
python -m acoustic_robotics demo --wav recordings/room_test.wav --trace runs/replay.json
```

Replace device 3 with your selected input device. If the microphone does not accept
48 kHz mono PCM16, choose a supported rate. The recorder does not normalize,
filter, or transmit data; the WAV replay still drives a **scripted** policy.
Inspect effective frequency response and noise processing separately for the
Bluetooth earbud microphone. Do not assume its advertised sample rate preserves
energy throughout the 5–12 kHz range.

### Calibrate the ambient noise baseline

Capture 20–30 seconds of room noise using the microphone, placement and gain
that will be used during the experiment. With NumPy and SciPy installed:

```powershell
python -m acoustic_robotics calibrate-noise recordings/room_test.wav --out runs/ambient_profile.json
```

The local report gives digital noise levels, spectral energy, short-window
percentiles, background transient counts and a provisional high-frequency event
gate where the sample rate supports 5–12 kHz. Repeat it with the robot powered
and moving without contact, then compare with independently labeled contact
recordings using the same setup. The gate flags acoustic events for inspection;
it cannot establish key position or seating.

## Previously generated acoustic dataset

Download the previously generated `lock_acoustic_dataset_18.zip` separately and
keep the raw audio outside the shared repository. Validate it locally:

```powershell
python -m acoustic_robotics dataset "C:/path/to/lock_acoustic_dataset_18.zip"
```

Source IDs 2, 15 and 17 are the initial reference clips. All other source IDs
are held out for the initial offline benchmark. Labels are approximate, not
ground-truth contact measurements. Reference summary is descriptive, not classifier
thresholds. The recordings and split are not used by the scripted mock policy.

### Offline benchmark scoring

After generating `runs/dataset_split.json`, prepare the private evaluator key:

```powershell
python -m acoustic_robotics benchmark runs/dataset_split.json --out runs/evaluator_key.json
```

The key assigns `interval_0001` onward in held-out manifest order. Keep the
manifest and key on the evaluator side: their paths contain labels. An inference
adapter must read WAVs locally and pass only allowed audio and interval IDs to
the model. This command does not run inference or create a model input bundle.
Preserve the manifest order for every condition; IDs are local to that manifest.

Save predictions as a JSON array, for example:

```json
[{"interval_id": "interval_0001", "label": "abstain", "latency_ms": 230}]
```

Labels are `no_contact`, `preinsertion_contact`, `insertion_transition`,
`seated_manipulation`, `withdrawal`, `seated_idle`, or `abstain`.

```powershell
python -m acoustic_robotics benchmark runs/dataset_split.json --predictions runs/predictions.json --out runs/score.json
```

The report includes a confusion matrix, per-class precision/recall/F1, macro-F1
over all six classes (zero for unsupported classes), coverage, abstention rate,
accuracy over all intervals, accuracy over answered intervals, and optional
caller-measured latency summaries. Missing predictions count as abstentions;
duplicates, unknown IDs/labels, invalid latency, and reference-source leakage
are rejected. Intervals have equal weight. These scores measure agreement with
approximate offline labels, not physical seating or independent generalization.
Keep separate prediction/report files for zero-shot, few-shot and audio + DSP.
Finalize the protocol before inference; do not tune on held-out scores.

## Hardware and model integration gates (NOT implemented)

1. Calibrate the assigned SO-101, gripper, fixture and safe work envelope with
   organizers, under supervision; verify physical stop and clearance.
2. Validate RUA read-only state and SDK version against the official
   [Python SDK](https://github.com/Hebbian-Robotics/rua/blob/main/hebbian_rua/client/README.md)
   before adding motion functionality. RUA protective geometry does not measure
   physical contact force.
3. Test raw audio with Astra on held-out examples before binding a real model
   adapter. Use a new model session at the handoff and deny camera content from
   both observations and tool results. Keep low-level telemetry inside the
   safety/controller interface.
4. Implement real-time timestamp synchronization and audio capture across actual
   execution windows, then perform supervised bounded trials. Use independent
   external verification, not merely agent assertions.

There are no calibrated coordinates, force limits, or real robot commands in this
version. Do not use the illustrative 3D trajectory as a hardware trajectory.
