# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "lv-chordia==1.1.0",
#   "torch>=2.0",
#   "numpy",
#   "librosa",
#   "soundfile",
#   "pooch",
# ]
# ///
"""
Produce reference data from the original Python lv-chordia pipeline, used by
`npm run validate` to check the TypeScript port (CQT, model, decoder, tuning).

    uv run tools/make_reference.py           # writes test/fixtures/<clip>/*

Per clip:
  meta.json        sample rates, frame count, librosa tuning estimate, true tuning (synthetic clips)
  native.f32       mono audio at its native rate (what a microphone would deliver)
  audio22k.f32     librosa.load(sr=22050) -- exactly what lv-chordia analyses
  cqt.f32          [T, 288] CQTV2 features (hybrid_cqt, tuning=None)
  probs.f32        ensemble-mean component probabilities, [T, 73+13+4+4+3+3]
  chords.json      lv-chordia chord_recognition() output (submission dictionary)
"""

import json
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from lv_chordia.chord_recognition import MODEL_NAMES, chord_recognition
from lv_chordia.chordnet_ismir_naive import ChordNet
from lv_chordia.mir.common import CACHE_DATA_PATH
from lv_chordia.settings import DEFAULT_HOP_LENGTH, DEFAULT_SR

OUT = Path(__file__).resolve().parent.parent / "test" / "fixtures"
NOTE = {"C": 0, "C#": 1, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}


def synth_progression(sr=48000, cents=25.0, seconds_per_chord=2.0):
    """Piano-ish additive synth; returns (audio, list of (start, end, label))."""
    prog = [
        ("C", [0, 4, 7], 0), ("A", [0, 3, 7], 0), ("F", [0, 4, 7], 0), ("G", [0, 4, 7, 10], 0),
        ("D", [0, 3, 7, 10], 0), ("G", [0, 4, 7], 0), ("C", [0, 4, 7, 11], 0), ("E", [0, 4, 7, 10], 4),
        ("A", [0, 3, 7], 0), ("F", [0, 4, 7], 0), ("D", [0, 3, 7], 0), ("G", [0, 4, 7, 10], 0),
    ]
    labels = ["C:maj", "A:min", "F:maj", "G:7", "D:min7", "G:maj", "C:maj7", "E:7/3", "A:min", "F:maj", "D:min", "G:7"]
    a4 = 440.0 * 2 ** (cents / 1200)
    n = int(sr * seconds_per_chord)
    t = np.arange(n) / sr
    env = np.minimum(t / 0.01, 1.0) * np.exp(-t * 1.2)
    out, segs = [], []
    rng = np.random.default_rng(0)
    for k, ((root, ivs, bass_iv), lab) in enumerate(zip(prog, labels)):
        r = NOTE[root]
        midi_root = 48 + r  # C3..B3 voicing
        notes = [midi_root + iv for iv in ivs]
        bass = 36 + (r + bass_iv) % 12  # bass note in octave 2
        y = np.zeros(n)
        for m, gain in [(bass, 0.8)] + [(x, 0.5) for x in notes] + [(notes[0] + 12, 0.3)]:
            f0 = a4 * 2 ** ((m - 69) / 12)
            for h in range(1, 9):
                if f0 * h > sr / 2 * 0.9:
                    break
                ph = rng.uniform(0, 2 * np.pi)
                y += gain * (0.6 ** (h - 1)) * np.sin(2 * np.pi * f0 * h * t + ph) * np.exp(-t * 0.4 * h)
        y *= env
        out.append(y)
        segs.append((k * seconds_per_chord, (k + 1) * seconds_per_chord, lab))
    y = np.concatenate(out)
    y = 0.3 * y / np.abs(y).max()
    y += 1e-3 * rng.standard_normal(len(y))  # a bit of room noise
    return y.astype(np.float32), segs


def ensemble_probs(cqt):
    x = torch.tensor(cqt[None, :, 18:270], dtype=torch.float32)
    acc = None
    for name in MODEL_NAMES:
        state = torch.load(os.path.join(CACHE_DATA_PATH, f"{name}.sdict"), map_location="cpu", weights_only=False)
        net = ChordNet(None)
        net.load_state_dict(state["net"])
        net.eval()
        with torch.no_grad():
            out = [torch.softmax(o, dim=1).numpy() for o in net(x)]
        acc = out if acc is None else [a + o for a, o in zip(acc, out)]
    return np.concatenate([a / len(MODEL_NAMES) for a in acc], axis=1)


def write_clip(name, native, native_sr, truth=None, true_cents=None):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    wav = d / "native.wav"
    sf.write(wav, native, native_sr, subtype="FLOAT")
    y, _ = librosa.load(str(wav), sr=DEFAULT_SR, mono=True)  # what lv-chordia's MusicIO does
    tuning_bins = float(librosa.estimate_tuning(y=y, sr=DEFAULT_SR, bins_per_octave=36))
    cqt = np.abs(
        librosa.hybrid_cqt(y, sr=DEFAULT_SR, bins_per_octave=36, fmin=librosa.note_to_hz("F#0"),
                           n_bins=288, tuning=None, hop_length=DEFAULT_HOP_LENGTH)
    ).T.astype(np.float32)
    probs = ensemble_probs(cqt).astype(np.float32)
    chords = chord_recognition(str(wav), "submission")
    native.astype(np.float32).tofile(d / "native.f32")
    y.astype(np.float32).tofile(d / "audio22k.f32")
    cqt.tofile(d / "cqt.f32")
    probs.tofile(d / "probs.f32")
    (d / "chords.json").write_text(json.dumps(chords, indent=1))
    meta = {
        "nativeSr": native_sr,
        "frames": int(cqt.shape[0]),
        "librosaTuningBins36": tuning_bins,
        "librosaTuningCents": tuning_bins * 100 / 3,
        "trueTuningCents": true_cents,
        "truth": truth,
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    wav.unlink()
    print(f"{name}: {cqt.shape[0]} frames, librosa tuning {meta['librosaTuningCents']:+.1f} cents, "
          f"{len(chords)} chord segments", file=sys.stderr)


def main():
    y, segs = synth_progression(cents=25.0)
    write_clip("synth_plus25c", y, 48000, truth=segs, true_cents=25.0)
    y, segs = synth_progression(cents=-14.0)
    write_clip("synth_minus14c", y, 48000, truth=segs, true_cents=-14.0)
    # A real recording (Kevin MacLeod, "Vibe Ace", CC-BY), first 45 s
    path = librosa.ex("vibeace")
    y, sr = librosa.load(path, sr=None, mono=True, duration=45.0)
    write_clip("vibeace", y, int(sr))


if __name__ == "__main__":
    main()
