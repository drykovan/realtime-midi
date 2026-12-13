# Audio-to-MIDI research workflow

## Embedded ML checkpoint

The VST3 embeds the acoustic-guitar pairs checkpoint from
`realtime-midi-ml/runs/acoustic-guitar-quality-v1/acoustic_pairs`. Use the
fixed gates from the live evaluation rather than the synthetic-only
calibration when regenerating the header.

```sh
python training/export_pitch_shared.py \
  ../realtime-midi-ml/runs/acoustic-guitar-quality-v1/acoustic_pairs/best.pt \
  src/PitchSharedWeights.h --onset 0.45 --activity 0.60
```

The header records the checkpoint and dataset hashes. The analysis
window and hop are 1,024 and 256 samples at 44.1 kHz. ML emits up to two
independent notes on MIDI channel 1. Auto Level and +6 dB input gain
start enabled for a new instance. Saved host parameters, including an
older attack threshold, take precedence on recall.
[Training comparison](https://github.com/drykovan/realtime-midi-ml/blob/main/reports/acoustic-guitar-quality/v1/comparison.json)

## Repository and Nota audit

The existing VST3 uses the JUCE adapter in `src/PluginProcessor.cpp` and a
standalone C++ core in `src/core`. `PitchDetector` detects transients through
fast/slow envelopes, tests periodicity against harmonic-grid energy and can
retry or use a recent spectrally supported root. It reports a root and a
dominant overtone. The adapter sends both on channel 1 when Send Overtones
is enabled for Classic.
`tests/CoreSmoke.cpp` covers the core, including a noisy pluck, while
`tests/Smoke.cpp` covers the JUCE adapter. Existing CI builds the plugin. The new
offline benchmark links the same core directly.

The original routing audit used `~/Documents/Nota Projects/realtime-midi-test.nota`.
Its first three audio tracks each contain Realtime MIDI followed by Analytiks.
The first has the explicit name Mouth Harp. The next two have no saved explicit
name. Saved audio inputs select hardware and live monitoring was off in the
snapshot inspected. That historical snapshot used separate IAC channels.
For the current plugin, route MIDI channel 1 to a receiving instrument
track and solo one source performance at a time.

The existing `.dev/nota/reload.sh build` and `deploy` steps build the same
IAC-enabled VST3, install it under the user's VST3 directory and launch Nota.
Close Nota before replacement, reopen the project from Open Recent and run
`.dev/nota/reload.sh verify` to compare the build stamp written by the plugin
with the running Nota PID. Clone the saved project before making substantial
integration changes. This experiment only read its metadata and an audio clip.

## Reproduce the smoke experiment

Run from the repository root with Python 3.12. The procedural renderer
produces five simplified timbre families for infrastructure validation. The
held-out split contains independent phrases from the same timbre families.

```sh
python -m venv .venv
# Activate the environment for your shell before continuing.
python -m pip install -r training/requirements.txt

python -m training generate --config training/configs/smoke.json --output training-data/procedural-v1
python -m training train --config training/configs/smoke.json --data training-data/procedural-v1 --run training-runs/procedural-v1
python -m training evaluate --data training-data/procedural-v1 --checkpoint training-runs/procedural-v1/best.pt --output training-runs/procedural-v1/test.json
python -m training infer --checkpoint training-runs/procedural-v1/best.pt --audio training-data/procedural-v1/audio/test-00000.flac --output training-runs/procedural-v1/predictions.json
python -m training export --checkpoint training-runs/procedural-v1/best.pt --output training-runs/procedural-v1/streaming.pt

cmake -S . -B build-research -DREALTIME_MIDI_BUILD_VST3=OFF -DREALTIME_MIDI_BUILD_RESEARCH_TOOLS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-research --config Release
ctest --test-dir build-research -C Release --output-on-failure
python -m training evaluate --data training-data/procedural-v1 --baseline build-research/RealtimeMIDIBaseline --output training-runs/dsp-baseline.json
```

For Visual Studio multi-config builds the executable is
`build-research/Release/RealtimeMIDIBaseline.exe`. To continue a stopped
training job, repeat the training command with `--resume`, using the same
configuration and manifest. A distinct run directory preserves an earlier
experiment. Generated audio, config snapshots, event reports and checkpoints
stay under ignored output directories. Paths can point to another disk.

## Render a VST3 instrument

Pedalboard hosts VST3 instruments offline on Windows and macOS. Begin with
Dexed and a pinned, dry preset. Validate the target guitar, bass and keyboard
plugins individually. Reverb, delay and preset-specific modulation can make
renders unsuitable for onset labels. [Pedalboard VST3 API](https://spotify.github.io/pedalboard/reference/pedalboard.html)

```sh
python -m training generate --config training/configs/vst-smoke.json --output training-data/dexed-v1 --vst3 "/path/to/Dexed.vst3"
```

Use `--preset "/path/to/patch.vstpreset"` to pass an explicit preset. The
manifest records the bundle and preset fingerprints and renderer version.
Without a preset it records factory-state provenance, which may depend on
machine settings. Each performance starts with a fresh instance. Retrying a
job verifies file hashes and skips intact examples.

The dataset uses 44.1 kHz mono PCM-16 FLAC, Standard MIDI files and JSON note
lists with timestamps in audio samples. The manifest maps relative paths,
stable IDs, split, synth identity, seed and file hashes. For the procedural
renderer, the acoustic onset is the first isolated sample crossing the
specified amplitude threshold. The ending is the generated support boundary.
VST3 examples retain MIDI command times and leave acoustic labels null. Training
and evaluation reject them unless explicitly invoked with `--allow-midi-proxy`.
Proxy timing is unsuitable for a sub-15-ms acoustic benchmark. VST3 release
tails can extend beyond the MIDI Note Off.

## Model and scoring

The first architecture is log-magnitude causal STFT, a learned projection,
a single unidirectional GRU and separate onset, offset, activity and pitch heads.
The default window and FFT take 2048 samples and the hop takes 176 samples
(3.99 ms). A frame contains audio available up to its timestamp. The GRU carries
state across chunks. Export captures the neural step with explicit hidden-state
input and output. The JSON sidecar describes the inputs, outputs and features.

The evaluation report contains reference and predicted events in samples,
matched counts, and timing summaries. Precision, recall and F1 use a 50 ms
one-to-one pairing. Causal recalls count matches from 0 through 5, 10 and 15 ms.
Early matches are reported separately. Pitch and octave rates are conditional
on a timing match. Event details support inspection by file and the summary
breaks results down by instrument, domain and label provenance. DSP timestamps
are emitted root-note times. Its repeated attack-head column uses that same
event stream because the production detector exports no separate raw onset.

Optional decoder settings use `prior_mode` of `auto`, `soft` or `strict`,
`expected_notes` as MIDI integers and `prior_logit_bias` for a soft prior.
The smoke model supports MIDI 36–84. Optional `augmentation` config keys
`mix`, `noise_only` and `noise_dbfs` select deterministic procedural noise
in training. Validation and test audio remain fixed.

## Local smoke results

Twelve CPU epochs on macOS took about 52 seconds for a 128-file, 700.5-second
procedural corpus. The held-out split had 192 reference notes across 16 files.

| Metric | Existing DSP | GRU |
| --- | ---: | ---: |
| Onset F1 at ±50 ms | 81.8% | 83.2% |
| Matched emitted notes, median nonnegative delay | 45.6 ms | 10.9 ms |
| Recall within 15 ms | 0.0% | 75.0% |
| Exact pitch among timing matches | 74.4% | 56.5% |
| Octave errors among timing matches | 19.5% | 1.8% |
| Repeated note recall | 58.1% | 27.4% |

These delays are measured against the synthetic acoustic labels. The GRU's
raw attack head had a 4.9 ms median delay and 59.4% timing precision. Export
parity passed, and GRU output events were identical for block sizes of 64,
128, 256, 512 and 1024 samples. An installed Dexed VST3 rendered five clips.
One holdout clip gave zero exact pitches among seven timing matches against
MIDI proxy labels. A short excerpt from the Nota project was run without
ground-truth labels. GPU and Windows execution are pending.

## Windows training computer

Use 64-bit Python 3.12 and a driver compatible with the selected CUDA wheel.
Install CUDA PyTorch first and verify that it sees the RTX 4090 before passing
`--device cuda` to the same training command. Jupyter is optional. [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/)

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r training/requirements.txt
& $py -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
& $py -m training generate --config training/configs/smoke.json --output training-data/procedural-v1
& $py -m training train --config training/configs/smoke.json --data training-data/procedural-v1 --run training-runs/windows-smoke --device cuda
```

For optional remote notebooks, run `jupyter lab --no-browser --ip=127.0.0.1`
on the Windows PC and keep authentication enabled. With key-authenticated
OpenSSH already configured on that PC and reachable only on the trusted LAN or
VPN, run `ssh -N -L 8888:127.0.0.1:8888 user@training-pc` on the Mac. Use the
token URL locally. Training runs as a separate CLI process. [Jupyter authentication](https://jupyter-server.readthedocs.io/en/stable/operators/security.html)

## Candidate real data and teachers

- GuitarSet offers per-string guitar recordings and note annotations. Use
  genuinely monophonic strings and split by performer or source performance
  before deriving excerpts. Check source rights for each package used. [GuitarSet release](https://zenodo.org/records/1302060)
- IDMT publishes annotated electric guitar and bass collections. Check the
  applicable provider terms for each collection before ingesting it. No IDMT
  recordings were used here. [Fraunhofer guitar dataset](https://www.idmt.fraunhofer.de/en/publications/datasets/guitar.html)
- URMP provides individually recorded ensemble stems. Inspect those with their
  per-instrument annotations and confirm terms for the exact release. TinySOL
  supplies CC BY 4.0 isolated notes, which are useful for pitch/timbre tests but
  do not supply phrased note transitions. [URMP](https://labsites.rochester.edu/air/projects/URMP.html) · [TinySOL](https://zenodo.org/records/3659365)
- NeuralNote v2 uses MuScriptor. Its application code is Apache-2.0 and the
  weights are CC BY-NC 4.0 with additional model terms. Keep any derivative
  labels separate pending review. Spotify Basic Pitch offers a published CLI
  and is a comparison candidate. Confirm the precise weights and their terms
  before using teacher outputs in training. The research project keeps
  NeuralNote draft labels local for live adaptation and evaluation.
  [NeuralNote](https://github.com/DamRsn/NeuralNote) · [MuScriptor terms](https://huggingface.co/MuScriptor/muscriptor-large) · [Basic Pitch](https://github.com/spotify/basic-pitch)

## Native ML replay

Enable `REALTIME_MIDI_BUILD_RESEARCH_TOOLS` with JUCE available and build
`RealtimeMIDIMlReplay`. The executable reads mono 44.1 kHz little-endian
float32 PCM on standard input and emits tab-separated sample index, pitch,
and 1 for Note On or 0 for Note Off. Pass the attack and activity thresholds
as the two positional arguments. Replay uses causal Auto Level.

The target defaults to the current source weights. To check a candidate,
export a header with `export_pitch_shared.py` and set
`REALTIME_MIDI_REPLAY_WEIGHTS` to that header in a separate build directory.
The native source and the selected header are copied into that build.
The ML repository's `probe_native_replay.py` compares the emitted Note On
events with Python on the same recorded inputs.
