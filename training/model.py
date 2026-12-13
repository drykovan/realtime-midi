"""Causal spectral frontend, frame targets, and streaming note decoder."""
import numpy as np
import torch
from torch import nn

from .data import PITCHES, RATE

COUNT = PITCHES[1]-PITCHES[0]+1


class Frontend:
    def __init__(self, config):
        self.window = config["window"]
        self.fft = config["fft"]
        self.hop = config["hop"]
        if not 0 < self.hop <= self.window <= self.fft:
            raise ValueError("Expected 0 < hop <= window <= FFT")
        self.taper = np.hanning(self.window).astype(np.float32)
        self.history = np.zeros(self.window-self.hop, dtype=np.float32)
        self.pending = np.empty(0, dtype=np.float32)
        self.consumed = 0

    def push(self, audio):
        samples = np.concatenate((self.pending, np.asarray(audio, dtype=np.float32)))
        complete = len(samples)//self.hop
        used = complete*self.hop
        self.pending = samples[used:].copy()
        if not complete:
            return np.empty((0, self.fft//2+1), np.float32), np.empty(0, np.int64)
        available = np.concatenate((self.history, samples[:used]))
        frames = np.lib.stride_tricks.sliding_window_view(available, self.window)[::self.hop]
        spectra = np.abs(np.fft.rfft(frames*self.taper, n=self.fft))
        features = np.log1p(spectra * (64.0/self.window)).astype(np.float32)
        self.history = available[used:].copy()
        clock = self.consumed + np.arange(1, complete+1, dtype=np.int64)*self.hop
        self.consumed += used
        return features, clock


class Detector(nn.Module):
    def __init__(self, bins, width):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(bins, width), nn.LayerNorm(width), nn.SiLU())
        self.recurrent = nn.GRU(width, width, batch_first=True)
        self.heads = nn.Linear(width, 3+COUNT)

    def forward(self, features, state=None):
        encoded, state = self.recurrent(self.projection(features), state)
        # Onset, offset and activity logits followed by MIDI pitch logits.
        return self.heads(encoded), state


def labels(notes, clock, hop, allow_midi=False):
    frames = np.zeros((len(clock), 3), np.float32)
    pitch = np.full(len(clock), -100, np.int64)
    for note in notes:
        on, off = note["acoustic_on"], note["acoustic_off"]
        if on is None or off is None:
            if not allow_midi:
                raise ValueError("Unaligned MIDI proxy labels require --allow-midi-proxy")
            on, off = note["midi_on"], note["midi_off"]
        active = (clock >= on) & (clock < off)
        frames[active, 2] = 1
        if not PITCHES[0] <= note["pitch"] <= PITCHES[1]:
            raise ValueError("Label pitch is outside the configured model range")
        pitch[active] = note["pitch"]-PITCHES[0]
        # Short positive causal intervals. References themselves stay unshifted.
        frames[(clock >= on) & (clock < on+3*hop), 0] = 1
        frames[(clock >= off) & (clock < off+3*hop), 1] = 1
    return frames, pitch


def logits_to_notes(logits, clock, config, final_sample):
    events, onsets = [], []
    active = None
    prior = config.get("expected_notes", [])
    mode = config.get("prior_mode", "auto")
    eligible = np.array([pitch-PITCHES[0] for pitch in prior], dtype=int)
    if mode not in ("auto", "soft", "strict") or np.any((eligible < 0) | (eligible >= COUNT)):
        raise ValueError("Invalid pitch prior")
    if mode != "auto" and not len(eligible):
        raise ValueError("Pitch prior requires expected_notes")
    last_high = False
    for row, sample in zip(logits, clock):
        onset, offset, activity = 1/(1+np.exp(-np.clip(row[:3], -60, 60)))
        high = onset >= config["onset"]
        attack = high and not last_high
        last_high = high
        if attack:
            onsets.append(int(sample))
        if active is not None and (attack or activity < config["activity_off"] or offset >= config["offset"]):
            active["off"] = int(sample)
            events.append(active)
            active = None
        if active is None and activity >= config["activity_on"] and (attack or offset < config["offset"]):
            pitches = row[3:].copy()
            if mode == "soft":
                pitches[eligible] += config.get("prior_logit_bias", 1.5)
            if mode == "strict":
                note = eligible[np.argmax(pitches[eligible])]
            else:
                note = np.argmax(pitches)
            active = {"on": int(sample), "pitch": int(note)+PITCHES[0]}
    if active is not None:
        active["off"] = final_sample
        events.append(active)
    return {"sample_rate": RATE, "notes": events, "onsets": onsets}
