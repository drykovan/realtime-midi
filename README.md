# Realtime MIDI

Realtime MIDI converts live audio to MIDI inside a VST3 host. The plugin
offers an ML detector and the Classic pitch detector. ML starts enabled
in a new instance and uses the embedded acoustic-guitar pairs checkpoint.
It analyzes a 1,024-sample window every 256 samples at 44.1 kHz. The current
operating point uses Auto Level, +6 dB input gain, a 45% attack gate, a 60%
activity gate, and up to two simultaneous MIDI voices on channel 1.

The acoustic-pair checkpoint improved offline Note On F1 on the held-out
cover excerpts from 7.47% to 9.69% and precision from 12.0% to 20.3% at
the same gates. The live labels are a NeuralNote draft. Nine of 42
independently reviewed attacks arrived within 30 ms, up from five. The
native detector replay also matched Python's pitch and sample index for
all 63 emitted events across those six excerpts.
[Quality report](https://github.com/drykovan/realtime-midi-ml/blob/main/reports/acoustic-guitar-quality/v1/comparison.json)

## Build and verification

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Enable `REALTIME_MIDI_ENABLE_IAC` for macOS IAC mirroring alongside
the host's MIDI output. For local builds for Nota, `.dev/nota/reload.sh build`
signs the macOS bundle after JUCE writes its VST3 manifest.
[Training, weights export, and native replay](training/WORKFLOW.md)
describes the checkpoint and validation workflow.
