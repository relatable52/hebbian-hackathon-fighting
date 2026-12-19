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
```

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
