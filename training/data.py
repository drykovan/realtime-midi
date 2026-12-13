"""Deterministic MIDI recipes, renderers and versioned FLAC manifests."""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

RATE = 44100
PITCHES = (36, 84)
FAMILIES = {
    "acoustic_like": (0.8, 0.7, 0.55, 0.25, 0.15),
    "electric_like": (0.6, 0.8, 0.45, 0.35, 0.19),
    "bass_like": (0.9, 0.6, 0.3, 0.25, 0.12),
    "harpsichord_like": (0.4, 0.8, 0.85, 0.4, 0.45),
    "wind_like": (0.9, 0.15, 0.5, 0.07, 0.2),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seed_for(seed, name):
    return int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "big")


def melody(seed, family, count):
    rng = np.random.default_rng(seed)
    # Quantize the recipe to the MIDI file's one-millisecond tick grid first.
    tick = 120
    low, high = (36, 59) if family == "bass_like" else PITCHES
    pitch = int(rng.integers(low, high + 1))
    tempo = int(rng.integers(78, 161))
    beat = 60000 / tempo
    notes = []
    for i in range(count):
        if i % 4 == 0:
            anchor = pitch
        elif i % 4 == 3:
            pitch = anchor
        else:
            pitch = int(np.clip(pitch + rng.choice([0, 0, -12, -5, -2, -1, 1, 2, 5, 12]), low, high))
        duration = max(80, round(beat * rng.choice([0.25, 0.5, 0.75, 1.0]) + rng.integers(-15, 16)))
        end = tick + duration
        notes.append(dict(pitch=pitch, velocity=int(rng.integers(50, 112)),
                          midi_on=round(tick * RATE / 1000), midi_off=round(end * RATE / 1000),
                          on_tick=tick, off_tick=end))
        tick = end + int(rng.choice([0, 15, 30, 55, 95, 150, 240]))
    return notes


def save_midi(path, notes):
    midi = mido.MidiFile(type=0, ticks_per_beat=500)
    track = midi.add_track()
    track.append(mido.MetaMessage("set_tempo", tempo=500000))
    previous = 0
    for note in notes:
        for kind, velocity, tick in (("note_on", note["velocity"], note["on_tick"]),
                                     ("note_off", 0, note["off_tick"])):
            track.append(mido.Message(kind, note=note["pitch"], velocity=velocity, time=tick-previous))
            previous = tick
    midi.save(path)


def render_procedural(notes, samples, family, seed):
    """Dry additive instrument, with a generated attack and a tapered ending."""
    audio = np.zeros(samples, dtype=np.float64)
    rng = np.random.default_rng(seed)
    for note in notes:
        on, off = note["midi_on"], note["midi_off"]
        t = np.arange(off-on) / RATE
        frequency = 440 * 2 ** ((note["pitch"]-69)/12)
        attack = rng.uniform(0.008, 0.026) if family == "wind_like" else rng.uniform(0.001, 0.006)
        decay = 0.55 if family == "wind_like" else rng.uniform(0.13, 0.38)
        envelope = np.minimum(1, (t + 1/RATE)/attack) * np.exp(-t/decay)
        envelope *= np.minimum(1, (t[-1]-t + 1/RATE)/0.012)
        signal = sum(gain * rng.uniform(0.65, 1.25) * np.sin(2*np.pi*frequency*h*t + rng.uniform(0, 6.28))
                     for h, gain in enumerate(FAMILIES[family], 1))
        audio[on:off] = signal * envelope * (note["velocity"]/127) * 0.32
        # Operational acoustic onset from the isolated envelope; padding before
        # the gate is silent and release is truncated at its known boundary.
        crossings = np.flatnonzero(np.abs(audio[on:off]) >= 0.003)
        if crossings.size == 0:
            raise ValueError(f"Synthetic note {note['pitch']} at sample {on} never crossed the onset threshold")
        note["acoustic_on"] = on + int(crossings[0])
        note["acoustic_off"] = off
    return audio


def binary_identity(path):
    path = Path(path)
    if path.is_file():
        return digest(path)
    hashes = [(p.relative_to(path).as_posix(), digest(p)) for p in sorted(path.rglob("*")) if p.is_file()]
    return hashlib.sha256(json.dumps(hashes, separators=(",", ":")).encode()).hexdigest()


def render_vst3(notes, samples, config, path, preset):
    import pedalboard
    plugin = pedalboard.load_plugin(str(path))
    if not plugin.is_instrument:
        raise ValueError("VST3 must advertise an instrument")
    if preset:
        plugin.load_preset(str(preset))
    messages = []
    for note in notes:
        messages.extend([(bytes([0x90, note["pitch"], note["velocity"]]), note["midi_on"]/RATE),
                         (bytes([0x80, note["pitch"], 0]), note["midi_off"]/RATE)])
    audio = plugin(messages, duration=samples/RATE, sample_rate=RATE, num_channels=2,
                   buffer_size=config["block_size"], reset=True)
    # MIDI labels remain explicitly unaligned. VST3 acoustic timing varies by patch.
    for note in notes:
        note["acoustic_on"] = note["acoustic_off"] = None
    return audio.mean(axis=0)


def generate(config, output, vst3=None, preset=None):
    root = Path(output)
    for subdir in ("audio", "midi", "annotations", "records"):
        (root/subdir).mkdir(parents=True, exist_ok=True)
    renderer = dict(config["renderer"])
    if vst3:
        path = Path(vst3).resolve(strict=True)
        preset = Path(preset).resolve(strict=True) if preset else None
        renderer.update(backend="vst3", plugin=path.name, binary_sha256=binary_identity(path),
                        preset=preset.name if preset else "factory-state",
                        preset_sha256=digest(preset) if preset else None, host=version("pedalboard"))
    elif preset or renderer["backend"] != "procedural":
        raise ValueError("VST3 rendering requires --vst3")
    recipe = {k: config[k] for k in ("schema", "dataset", "seed", "examples", "notes_per_example")}
    recipe["renderer"] = renderer
    if (root/"recipe.json").exists() and read_json(root/"recipe.json") != recipe:
        raise ValueError("Dataset recipe changed; use a new output directory")
    write_json(root/"recipe.json", recipe)
    records = []
    for split, count in config["examples"].items():
        for index in range(count):
            key = f"{split}-{index:05d}"
            sidecar = root/"records"/f"{key}.json"
            if sidecar.exists():
                record = read_json(sidecar)
                if all((root/name).is_file() and digest(root/name) == expected
                       for name, expected in record["sha256"].items()):
                    records.append(record)
                    continue
            family = list(FAMILIES)[index % len(FAMILIES)]
            seed = seed_for(config["seed"], key)
            notes = melody(seed, family, config["notes_per_example"])
            samples = notes[-1]["midi_off"] + RATE//2
            audio = (render_vst3(notes, samples, renderer, path, preset) if vst3 else
                     render_procedural(notes, samples, family, seed))
            if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.001:
                raise ValueError(f"Silent or non-finite render: {key}")
            audio = audio / max(1.0, np.max(np.abs(audio))/0.95)
            record = dict(id=key, split=split, seed=seed, family=path.stem if vst3 else family,
                          domain="synthetic", label_source="midi_proxy" if vst3 else "synthetic_acoustic",
                          audio=f"audio/{key}.flac", midi=f"midi/{key}.mid",
                          annotations=f"annotations/{key}.json", sample_rate=RATE,
                          samples=len(audio), channels=1, subtype="PCM_16",
                          renderer=renderer, generator_version=1)
            target = root/record["audio"]
            temp = target.with_suffix(".tmp")
            sf.write(temp, audio, RATE, subtype="PCM_16", format="FLAC")
            temp.replace(target)
            save_midi(root/record["midi"], notes)
            write_json(root/record["annotations"], notes)
            record["sha256"] = {record[k]: digest(root/record[k]) for k in ("audio", "midi", "annotations")}
            write_json(sidecar, record)
            records.append(record)
    temp = root/"manifest.tmp"
    temp.write_text("".join(json.dumps(row, sort_keys=True)+"\n" for row in records), encoding="utf-8")
    temp.replace(root/"manifest.jsonl")
    return records


def manifest(root):
    return [json.loads(line) for line in (Path(root)/"manifest.jsonl").read_text(encoding="utf-8").splitlines()]
