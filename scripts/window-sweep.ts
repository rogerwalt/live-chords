/** Accuracy / speed of the live engine vs. analysis window length (npx tsx scripts/window-sweep.ts). */
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-node";
import { ChordNetEnsemble, type OrtLike } from "../src/model/ensemble";
import { LiveEngine } from "../src/engine/live";
import { FIXTURE_NAMES, loadFixture } from "./fixtures";

const M = new URL("../public/models/", import.meta.url).pathname;
const vocab = JSON.parse(readFileSync(M + "vocab.json", "utf8"));
const majmin = (l: string) => l === "N" ? "N" : l.split(":")[0] + (/^(min|hdim|dim)/.test(l.split(":")[1]) ? "m" : "");

async function main() {
  const ens = await ChordNetEnsemble.create(ort as unknown as OrtLike,
    [0, 1, 2, 3, 4].map((i) => new Uint8Array(readFileSync(`${M}chordnet_s${i}.onnx`))), { intraOpNumThreads: 1 });
  for (const win of [1, 1.5, 2, 3, 4, 8]) {
    let n = 0, ok = 0, exact = 0, ms = 0;
    for (const name of FIXTURE_NAMES) {
      const fx = loadFixture(name);
      const at = (t: number) => fx.chords.find((c) => t >= c.start_time && t < c.end_time)?.chord ?? "N";
      const eng = new LiveEngine(ens, vocab, fx.meta.nativeSr, { models: 2, windowSec: win });
      const every = Math.round(0.25 * fx.meta.nativeSr);
      let next = every;
      for (let i = 0; i < fx.native.length; i += 2048) {
        eng.pushAudio(fx.native.subarray(i, i + 2048));
        if (i + 2048 < next) continue;
        next += every;
        const r = await eng.analyse();
        if (!r || r.lowSignal || r.chordTime < 2.5) continue;
        const want = at(r.chordTime);
        if (at(r.chordTime - 0.15) !== want || at(r.chordTime + 0.15) !== want) continue;
        n++; ms += r.inferenceMs;
        if (majmin(r.chord.name) === majmin(want)) ok++;
        if (r.chord.name === want) exact++;
      }
    }
    console.log(`window ${String(win).padStart(3)} s: root+maj/min ${(100 * ok / n).toFixed(1)}%, exact ${(100 * exact / n).toFixed(1)}%, ${(ms / n).toFixed(0)} ms/update (2 models)`);
  }
}
main();
