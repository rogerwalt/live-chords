/**
 * Validate the TypeScript port against the original Python lv-chordia pipeline.
 *
 *   uv run tools/make_reference.py   # once, creates test/fixtures
 *   npm run validate
 *
 * Checks, per fixture clip:
 *  1. decoder  - Python ensemble probabilities -> TS HMM decoder == lv-chordia chord segments
 *  2. cqt      - TS streaming CQT vs librosa.hybrid_cqt (cosine similarity per frame)
 *  3. model    - ONNX on librosa CQT vs PyTorch probabilities
 *  4. offline  - TS CQT -> ONNX ensemble -> decoder, frame agreement with lv-chordia
 *  5. live     - native-rate audio streamed through LiveEngine (tuning estimated on the fly,
 *                sliding window), agreement of reported chords with lv-chordia
 */
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-node";
import { BIN_LO, HOP, N_OUT, SR, StreamingCQT } from "../src/dsp/cqt";
import { ChordDecoder, segments } from "../src/model/decoder";
import { ChordNetEnsemble, type OrtLike } from "../src/model/ensemble";
import type { VocabFile } from "../src/model/vocab";
import { LiveEngine } from "../src/engine/live";
import { FIXTURE_NAMES, loadFixture, type Fixture } from "./fixtures";

const MODELS = new URL("../public/models/", import.meta.url).pathname;
const vocab: VocabFile = JSON.parse(readFileSync(MODELS + "vocab.json", "utf8"));
const FRAME = HOP / SR;
const EXPECTED_KEY: Record<string, string> = { synth_plus25c: "C major", synth_minus14c: "C major", vibeace: "E major" };
let failures = 0;

function check(ok: boolean, label: string, detail: string) {
  console.log(`  ${ok ? "PASS" : "FAIL"}  ${label.padEnd(9)} ${detail}`);
  if (!ok) failures++;
}

function labelAt(chords: Fixture["chords"], t: number): string {
  for (const c of chords) if (t >= c.start_time && t < c.end_time) return c.chord;
  return chords[chords.length - 1].chord;
}

/** Root+quality equivalence ignoring inversion and extensions beyond 7ths (for a lenient score). */
function majmin(label: string): string {
  if (label === "N") return "N";
  const [root, rest] = label.split(":");
  const q = rest.split("/")[0];
  return root + ":" + (q.startsWith("min") || q === "hdim7" || q === "dim" || q === "dim7" ? "min" : "maj");
}

function probsFromFixture(fx: Fixture) {
  const dims = vocab.dims;
  const total = dims.reduce((a, b) => a + b, 0);
  const T = fx.meta.frames;
  const parts = dims.map((d) => new Float32Array(T * d));
  for (let t = 0; t < T; t++) {
    let o = 0;
    dims.forEach((d, i) => {
      parts[i].set(fx.probs.subarray(t * total + o, t * total + o + d), t * d);
      o += d;
    });
  }
  return { T, dims, parts };
}

async function main() {
  const models = [0, 1, 2, 3, 4].map((i) => new Uint8Array(readFileSync(`${MODELS}chordnet_s${i}.onnx`)));
  const ensemble = await ChordNetEnsemble.create(ort as unknown as OrtLike, models, { intraOpNumThreads: 1 });
  const decoder = new ChordDecoder(vocab.dicts.submission);

  for (const name of FIXTURE_NAMES) {
    const fx = loadFixture(name);
    const T = fx.meta.frames;
    console.log(`\n${name}  (${(T * FRAME).toFixed(1)} s, mic rate ${fx.meta.nativeSr} Hz)`);

    // 1. decoder parity
    {
      const probs = probsFromFixture(fx);
      const path = decoder.viterbi(decoder.observations(probs), T, true);
      const segs = segments(path).map((s) => ({
        start_time: +(s.start * FRAME).toFixed(2),
        end_time: +(s.end * FRAME).toFixed(2),
        chord: decoder.chords[s.chord].name,
      }));
      const same = JSON.stringify(segs) === JSON.stringify(fx.chords);
      check(same, "decoder", same ? `${segs.length} segments identical to lv-chordia` :
        `differs: ${segs.map((s) => s.chord).join(" ")}`);
    }

    // 2. CQT parity
    const cqt = new StreamingCQT(fx.meta.librosaTuningCents);
    const frames: Float32Array[] = [];
    const t0 = performance.now();
    for (let i = 0; i < fx.audio22k.length; i += 1024) frames.push(...cqt.push(fx.audio22k.subarray(i, i + 1024)));
    frames.push(...cqt.push(new Float32Array(SR * 2))); // flush the tail (librosa zero-pads)
    const cqtMs = performance.now() - t0;
    {
      let cosSum = 0, cosMin = 1;
      for (let t = 0; t < T; t++) {
        let ab = 0, aa = 0, bb = 0;
        for (let b = 0; b < N_OUT; b++) {
          const a = frames[t][b], r = fx.cqt[t * 288 + BIN_LO + b];
          ab += a * r; aa += a * a; bb += r * r;
        }
        const c = aa > 0 && bb > 0 ? ab / Math.sqrt(aa * bb) : 1;
        cosSum += c; cosMin = Math.min(cosMin, c);
      }
      const mean = cosSum / T;
      check(mean > 0.999 && cosMin > 0.99, "cqt",
        `cosine mean ${mean.toFixed(5)}, min ${cosMin.toFixed(4)}; ${(cqtMs / (T * FRAME)).toFixed(1)} ms per s of audio`);
    }

    // 3. ONNX vs PyTorch on identical input
    const lib = new Float32Array(T * N_OUT);
    for (let t = 0; t < T; t++) lib.set(fx.cqt.subarray(t * 288 + BIN_LO, t * 288 + BIN_LO + N_OUT), t * N_OUT);
    {
      const p = await ensemble.run(lib, T, 5);
      const ref = probsFromFixture(fx);
      let err = 0;
      p.parts.forEach((a, i) => a.forEach((v, j) => (err = Math.max(err, Math.abs(v - ref.parts[i][j])))));
      check(err < 2e-3, "model", `max |onnx - torch| = ${err.toExponential(2)} (float32 drift over long LSTM inputs)`);
    }

    // 4. full offline pipeline in TS
    {
      const x = new Float32Array(T * N_OUT);
      for (let t = 0; t < T; t++) x.set(frames[t], t * N_OUT);
      const ti = performance.now();
      const p = await ensemble.run(x, T, 5);
      const inferMs = performance.now() - ti;
      const path = decoder.viterbi(decoder.observations(p), T, true);
      let same = 0, mm = 0;
      for (let t = 0; t < T; t++) {
        const want = labelAt(fx.chords, t * FRAME), got = decoder.chords[path[t]].name;
        if (want === got) same++;
        if (majmin(want) === majmin(got)) mm++;
      }
      check(same / T > 0.9 && mm / T > 0.98, "offline",
        `frames matching lv-chordia: exact ${(100 * same / T).toFixed(1)}%, root+maj/min ${(100 * mm / T).toFixed(1)}% ` +
        `(5 models, ${(inferMs / (T * FRAME)).toFixed(0)} ms per s of audio)`);
    }

    // 5. live streaming simulation (mic rate, tuning starts at 440 Hz)
    const LIVE = [{ models: 2, windowSec: 1, min: 0.6 }, { models: 1, windowSec: 8, min: 0.85 }, { models: 2, windowSec: 8, min: 0.85 }, { models: 5, windowSec: 8, min: 0.85 }];
    for (const { models: nModels, windowSec, min } of LIVE) {
      const eng = new LiveEngine(ensemble, vocab, fx.meta.nativeSr, { models: nModels, windowSec });
      const chunk = 2048;
      const every = Math.round(0.25 * fx.meta.nativeSr);
      let nextAnalyse = every, n = 0, same = 0, mm = 0, ms = 0, conf = 0, lag = 0;
      let keyTxt = "", keyName = "";
      const skip = 2.5; // first seconds: window still filling
      for (let i = 0; i < fx.native.length; i += chunk) {
        eng.pushAudio(fx.native.subarray(i, i + chunk));
        if (i + chunk < nextAnalyse) continue;
        nextAnalyse += every;
        const r = await eng.analyse();
        if (r?.key.key) keyName = r.key.key.name;
        if (r?.key.key) keyTxt = `${r.key.key.name} ${Math.round(100 * r.key.key.p)}%`;
        if (!r || r.lowSignal || r.chordTime < skip) continue;
        // ignore 0.15 s around reference chord changes (boundary jitter)
        const want = labelAt(fx.chords, r.chordTime);
        if (labelAt(fx.chords, r.chordTime - 0.15) !== want || labelAt(fx.chords, r.chordTime + 0.15) !== want) continue;
        n++; ms += r.inferenceMs; conf += r.chord.p; lag += r.audioTime - r.chordTime;
        if (r.chord.name === want) same++;
        if (majmin(r.chord.name) === majmin(want)) mm++;
      }
      const ts = eng.tuningState;
      const truth = fx.meta.trueTuningCents;
      const tuneTxt = truth === null ? `estimate ${ts.cents.toFixed(1)} c (librosa, wrapped to 1/3 semitone: ${fx.meta.librosaTuningCents.toFixed(1)} c)` :
        `estimate ${ts.cents.toFixed(1)} c vs true ${truth} c`;
      const okTune = truth === null || Math.abs(ts.cents - truth) < 3;
      check(mm / n > min && okTune && keyName === EXPECTED_KEY[name], `live ${nModels}m/${windowSec}s`,
        `exact ${(100 * same / n).toFixed(1)}%, root+maj/min ${(100 * mm / n).toFixed(1)}%, mean conf ${(conf / n).toFixed(2)}, ` +
        `lag ${(lag / n).toFixed(2)} s, ${(ms / n).toFixed(0)} ms/inference; key ${keyTxt}; tuning ${tuneTxt}`);
    }
  }
  // 6. signal gate: quiet noise must not be analysed, music right after it must be
  {
    const fx = loadFixture("synth_plus25c");
    const sr = fx.meta.nativeSr;
    const noise = Float32Array.from({ length: sr * 4 }, () => (Math.random() * 2 - 1) * 10 ** (-65 / 20) * Math.sqrt(3));
    const eng = new LiveEngine(ensemble, vocab, sr, { models: 1 });
    const results: { t: number; low: boolean }[] = [];
    let modelRuns = 0;
    const audio = new Float32Array(noise.length + sr * 6);
    audio.set(noise);
    audio.set(fx.native.subarray(0, sr * 6), noise.length);
    for (let i = 0; i < audio.length; i += 2048) {
      eng.pushAudio(audio.subarray(i, i + 2048));
      if ((i / 2048) % 5 !== 0) continue;
      const r = await eng.analyse();
      if (!r) continue;
      if (!r.lowSignal) modelRuns += r.chordTime < 3.5 ? 1 : 0;
      results.push({ t: r.chordTime, low: r.lowSignal });
    }
    const quietOk = results.filter((x) => x.t > 1.2 && x.t < 3.6).every((x) => x.low);
    const loudOk = results.filter((x) => x.t > 4.6).every((x) => !x.low);
    const last = (await eng.analyse())!;
    const quietSeg = last.timeline.find((s) => s.quiet);
    check(quietOk && loudOk && modelRuns === 0 && !!quietSeg && last.series.levelDb.some((v) => v < -60), "gate",
      `-65 dBFS noise not analysed (${modelRuns} model runs), music after it analysed: ${loudOk}; ` +
      `timeline starts with "${quietSeg?.pretty}" ${quietSeg ? (quietSeg.end - quietSeg.start).toFixed(1) : "?"} s; ` +
      `last chord ${last.chord.pretty} with runner-ups ${last.timeline.at(-1)!.alternatives.map((a) => `${a.pretty} ${Math.round(100 * a.p)}%`).join(", ")}`);
  }

  console.log(failures ? `\n${failures} check(s) failed` : "\nall checks passed");
  process.exit(failures ? 1 : 0);
}

main();
