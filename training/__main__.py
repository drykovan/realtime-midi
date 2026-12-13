"""CLI for generation, causal training, inference and evaluation."""
import argparse
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .data import RATE, digest, generate, manifest, read_json, seed_for, write_json
from .metrics import report
from .model import Detector, Frontend, labels, logits_to_notes


class TrainingSet(Dataset):
    def __init__(self, root, split, config, allow_midi, epoch=None):
        self.root = Path(root)
        self.records = [record for record in manifest(root) if record["split"] == split]
        self.config = config
        self.allow_midi = allow_midi
        self.epoch = epoch
        if not self.records:
            raise ValueError(f"Empty split: {split}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        notes = read_json(self.root/record["annotations"])
        audio, rate = sf.read(self.root/record["audio"], dtype="float32")
        if rate != RATE or audio.ndim != 1 or len(audio) != record["samples"]:
            raise ValueError(f"Invalid mono audio format for {record['id']}")
        augmentation = self.config.get("augmentation", {})
        if self.epoch is not None and augmentation:
            rng = np.random.default_rng(seed_for(self.config["seed"], f"{self.epoch}:{record['id']}"))
            choice = rng.random()
            level = 10 ** (augmentation.get("noise_dbfs", -44)/20)
            if choice < augmentation.get("noise_only", 0):
                audio = (rng.standard_normal(len(audio))*level).astype(np.float32)
                notes = []
            elif choice < augmentation.get("noise_only", 0) + augmentation.get("mix", 0):
                audio += (rng.standard_normal(len(audio))*level).astype(np.float32)
        frontend = Frontend(self.config["features"])
        x, clock = frontend.push(audio)
        y, pitch = labels(notes, clock, frontend.hop, self.allow_midi)
        return tuple(torch.from_numpy(a) for a in (x, y, pitch))


def collate(items):
    x, y, pitch = zip(*items)
    lengths = torch.tensor([len(a) for a in x])
    mask = torch.arange(lengths.max())[None, :] < lengths[:, None]
    return pad_sequence(x, batch_first=True), pad_sequence(y, batch_first=True), \
        pad_sequence(pitch, batch_first=True, padding_value=-100), mask


def new_model(config):
    return Detector(config["features"]["fft"]//2+1, config["model"]["width"])


def batch_loss(model, batch, device):
    x, y, pitch, mask = (v.to(device) for v in batch)
    logits, _ = model(x)
    weights = logits.new_tensor([9.0, 9.0, 1.0])
    binary = F.binary_cross_entropy_with_logits(logits[mask][:, :3], y[mask], pos_weight=weights)
    selected = pitch[mask]
    loss = F.cross_entropy(logits[mask][:, 3:], selected, ignore_index=-100, reduction="sum")
    return binary + loss/(selected != -100).sum().clamp_min(1)


def save_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def train(args):
    config = read_json(args.config)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    signature = dict(config=config, manifest_sha256=digest(Path(args.data)/"manifest.jsonl"),
                     allow_midi_proxy=args.allow_midi_proxy)
    identity = run/"experiment.json"
    if identity.exists():
        if not args.resume or read_json(identity)["signature"] != signature:
            raise ValueError("Run already exists. Resume with the identical config and manifest.")
    else:
        if args.resume:
            raise ValueError("No existing run metadata to resume")
        write_json(identity, dict(signature=signature, platform=platform.platform(),
                                  torch=torch.__version__, device=args.device))
    device = torch.device(args.device)
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    model = new_model(config).to(device)
    settings = config["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    validation = TrainingSet(args.data, "validation", config, args.allow_midi_proxy)
    first, best, history = 0, float("inf"), []
    checkpoint = run/"last.pt"
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first, best, history = state["epoch"], state["best"], state["history"]
    options = dict(batch_size=settings["batch_size"], num_workers=settings["workers"],
                   collate_fn=collate, pin_memory=device.type=="cuda")
    validation_loader = DataLoader(validation, **options)
    for i in range(first, settings["epochs"]):
        start = time.perf_counter()
        model.train()
        dataset = TrainingSet(args.data, "train", config, args.allow_midi_proxy, epoch=i)
        loader = DataLoader(dataset, **options, shuffle=True, generator=torch.Generator().manual_seed(config["seed"]+i))
        losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            validation_loss = float(np.mean([float(batch_loss(model, batch, device)) for batch in validation_loader]))
        row = dict(epoch=i+1, train=float(np.mean(losses)), validation=validation_loss,
                   seconds=round(time.perf_counter()-start, 3))
        history.append(row)
        if validation_loss < best:
            best = validation_loss
            save_checkpoint(run/"best.pt", dict(config=config, model=model.state_dict(), epoch=i+1))
        save_checkpoint(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                         epoch=i+1, history=history, best=best))
        write_json(run/"training.json", history)
        print(json.dumps(row), flush=True)


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = new_model(state["config"])
    model.load_state_dict(state["model"])
    model.eval()
    return model, state["config"]


def infer(model, config, path, block):
    frontend = Frontend(config["features"])
    logits, clocks = [], []
    state = None
    infer_seconds = 0.0
    with sf.SoundFile(path) as stream, torch.inference_mode():
        if stream.samplerate != RATE or stream.channels != 1:
            raise ValueError("Inference currently expects 44.1 kHz mono audio")
        for audio in stream.blocks(blocksize=block, dtype="float32"):
            x, clock = frontend.push(audio)
            if len(x):
                start = time.perf_counter()
                values, state = model(torch.from_numpy(x)[None], state)
                infer_seconds += time.perf_counter()-start
                logits.append(values[0].numpy())
                clocks.append(clock)
        samples = stream.frames
    result = logits_to_notes(np.concatenate(logits) if logits else [],
                             np.concatenate(clocks) if clocks else [], config["decoder"], samples)
    result["inference_seconds"] = infer_seconds
    return result


def evaluate(args):
    root = Path(args.data)
    model, config = load_model(args.checkpoint) if args.checkpoint else (None, None)
    rows, details = [], []
    start = time.perf_counter()
    for record in manifest(root):
        if record["split"] != args.split:
            continue
        truth = []
        for note in read_json(root/record["annotations"]):
            on, off = note["acoustic_on"], note["acoustic_off"]
            if on is None or off is None:
                if not args.allow_midi_proxy:
                    raise ValueError("This evaluation requires aligned labels or --allow-midi-proxy")
                on, off = note["midi_on"], note["midi_off"]
            truth.append(dict(on=on, off=off, pitch=note["pitch"]))
        if model is not None:
            result = infer(model, config, root/record["audio"], args.block)
        else:
            audio, rate = sf.read(root/record["audio"], dtype="float32")
            process = subprocess.run([args.baseline, str(rate), str(args.window), str(args.sensitivity)],
                                     input=audio.astype("<f4").tobytes(), capture_output=True, check=True)
            notes = json.loads(process.stdout)
            result = {"notes": notes, "onsets": [n["on"] for n in notes]}
        rows.append((record, {"notes": truth, "samples": record["samples"]}, result))
        details.append(dict(id=record["id"], label_source=record["label_source"], truth=truth, predicted=result))
    if not rows:
        raise ValueError(f"Empty evaluation split: {args.split}")
    metrics = report(rows)
    out = dict(metrics=metrics, split=args.split, block_size=args.block if model is not None else None,
               baseline_window_ms=args.window if model is None else None,
               baseline_sensitivity=args.sensitivity if model is None else None,
               manifest_sha256=digest(root/"manifest.jsonl"),
               detector_sha256=digest(args.checkpoint or args.baseline),
               wall_seconds=round(time.perf_counter()-start, 3), examples=details)
    if model is not None:
        out["inference_seconds"] = round(sum(row[2]["inference_seconds"] for row in rows), 3)
        out["parameters"] = sum(p.numel() for p in model.parameters())
    write_json(args.output, out)
    print(json.dumps(metrics["overall"], indent=2))


def export(args):
    model, config = load_model(args.checkpoint)
    bins = config["features"]["fft"]//2+1
    width = config["model"]["width"]
    with torch.inference_mode():
        step = torch.jit.trace(model, (torch.zeros(1, 1, bins), torch.zeros(1, 1, width)))
        for length in (1, 7):
            x = torch.randn(1, length, bins)
            h = torch.zeros(1, 1, width)
            for expected, actual in zip(model(x, h), step(x, h)):
                torch.testing.assert_close(actual, expected)
        step.save(args.output)
    write_json(Path(args.output).with_suffix(".json"), dict(config=config, model_sha256=digest(args.output),
               input={"features": ["batch", "frames", bins], "state": [1, "batch", width]},
               output=["frame_logits", "next_state"], dtype="float32"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=2)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("generate")
    create.add_argument("--config", required=True)
    create.add_argument("--output", required=True)
    create.add_argument("--vst3")
    create.add_argument("--preset")
    fit = sub.add_parser("train")
    for flag in ("config", "data", "run"):
        fit.add_argument(f"--{flag}", required=True)
    fit.add_argument("--device", default="cpu")
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--allow-midi-proxy", action="store_true")
    save = sub.add_parser("export")
    save.add_argument("--checkpoint", required=True)
    save.add_argument("--output", required=True)
    for command in ("infer", "evaluate"):
        action = sub.add_parser(command)
        action.add_argument("--output", required=True)
        action.add_argument("--block", type=int, default=128)
        if command == "evaluate":
            which = action.add_mutually_exclusive_group(required=True)
            which.add_argument("--checkpoint")
            which.add_argument("--baseline")
            action.add_argument("--window", type=float, default=45)
            action.add_argument("--sensitivity", type=float, default=50)
            action.add_argument("--data", required=True)
            action.add_argument("--split", default="test")
            action.add_argument("--allow-midi-proxy", action="store_true")
        else:
            action.add_argument("--checkpoint", required=True)
            action.add_argument("--audio", required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "generate":
        rows = generate(read_json(args.config), args.output, args.vst3, args.preset)
        print(f"{len(rows)} recordings, {sum(r['samples'] for r in rows)/RATE:.1f} s")
    elif args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "export":
        export(args)
    else:
        model, config = load_model(args.checkpoint)
        write_json(args.output, infer(model, config, args.audio, args.block))


if __name__ == "__main__":
    main()
