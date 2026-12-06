import { readFileSync, existsSync } from "node:fs";

export const FIXTURES = new URL("../test/fixtures/", import.meta.url).pathname;

export interface Fixture {
  name: string;
  meta: {
    nativeSr: number;
    frames: number;
    librosaTuningBins36: number;
    librosaTuningCents: number;
    trueTuningCents: number | null;
    truth: [number, number, string][] | null;
  };
  native: Float32Array;
  audio22k: Float32Array;
  cqt: Float32Array; // [frames, 288]
  probs: Float32Array; // [frames, 100]
  chords: { start_time: number; end_time: number; chord: string }[];
}

const f32 = (p: string) => {
  const b = readFileSync(p);
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
};

export function loadFixture(name: string): Fixture {
  const d = FIXTURES + name + "/";
  if (!existsSync(d)) throw new Error(`missing fixture ${d}; run: uv run tools/make_reference.py`);
  return {
    name,
    meta: JSON.parse(readFileSync(d + "meta.json", "utf8")),
    native: f32(d + "native.f32"),
    audio22k: f32(d + "audio22k.f32"),
    cqt: f32(d + "cqt.f32"),
    probs: f32(d + "probs.f32"),
    chords: JSON.parse(readFileSync(d + "chords.json", "utf8")),
  };
}

export const FIXTURE_NAMES = ["synth_plus25c", "synth_minus14c", "vibeace"];
