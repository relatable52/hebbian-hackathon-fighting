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
